"""
Sentiment-Based Product Review Search Engine - Flask Backend
"""

from flask import Flask, render_template, request, jsonify
import pickle
import os
import re
import pandas as pd
from collections import defaultdict
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Global variables for index and preprocessor
inverted_index = None
preprocessor = None

class TextPreprocessor:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        """Clean text by removing special characters and converting to lowercase"""
        if pd.isna(text):
            return ""
        # Convert to string and lowercase
        text = str(text).lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text

    def tokenize(self, text):
        """Tokenize text into words"""
        return word_tokenize(text)

    def remove_stopwords(self, tokens):
        """Remove stopwords from tokens"""
        return [token for token in tokens if token not in self.stop_words]

    def stem_tokens(self, tokens):
        """Apply stemming to tokens"""
        return [self.stemmer.stem(token) for token in tokens]

    def preprocess(self, text):
        """Complete preprocessing pipeline"""
        # Clean text
        text = self.clean_text(text)
        # Tokenize
        tokens = self.tokenize(text)
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        # Stem tokens
        tokens = self.stem_tokens(tokens)
        return tokens

class InvertedIndex:
    """Inverted Index class for loading and searching"""
    def __init__(self):
        self.index = defaultdict(set)
        self.documents = {}

    def search(self, query_tokens, sentiment_filter=None, sentiment_source='vader'):
        """Search for documents matching query tokens and sentiment filter"""
        if not query_tokens:
            # If no query, return all documents with sentiment filter
            result_docs = set(self.documents.keys())
        else:
            # Find documents containing all query terms (AND operation)
            result_docs = None
            for token in query_tokens:
                if token in self.index:
                    if result_docs is None:
                        result_docs = self.index[token].copy()
                    else:
                        result_docs &= self.index[token]
                else:
                    # Token not found, no results
                    result_docs = set()
                    break

        if result_docs is None:
            result_docs = set()

        # Apply sentiment filter
        if sentiment_filter and sentiment_filter != 'all':
            sentiment_key = f'{sentiment_source}_sentiment'
            result_docs = {
                doc_id for doc_id in result_docs
                if self.documents[doc_id][sentiment_key] == sentiment_filter
            }

        # Return documents sorted by rating
        results = [self.documents[doc_id] for doc_id in result_docs]
        results.sort(key=lambda x: x.get('rate', 0), reverse=True)
        return results

    def load(self, filepath):
        """Load index from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        # Convert lists back to sets
        self.index = defaultdict(set, {k: set(v) for k, v in data['index'].items()})
        self.documents = data['documents']
        print(f"Index loaded: {len(self.documents)} documents, {len(self.index)} unique terms")

def load_search_engine():
    """Load the inverted index and preprocessor"""
    global inverted_index, preprocessor

    # Check if index files exist
    if not os.path.exists('inverted_index.pkl'):
        print("ERROR: inverted_index.pkl not found!")
        print("Please run the Jupyter notebook first to generate the index.")
        return False

    if not os.path.exists('preprocessor.pkl'):
        print("ERROR: preprocessor.pkl not found!")
        print("Please run the Jupyter notebook first to generate the preprocessor.")
        return False

    try:
        # Load inverted index
        inverted_index = InvertedIndex()
        inverted_index.load('inverted_index.pkl')

        # Load preprocessor
        with open('preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)

        print("Search engine loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading search engine: {e}")
        return False

@app.route('/')
def index():
    """Render the search interface"""
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    """Handle search requests"""
    global inverted_index, preprocessor

    if inverted_index is None or preprocessor is None:
        return jsonify({
            'error': 'Search engine not initialized. Please run the Jupyter notebook first.'
        }), 500

    try:
        # Get search parameters
        data = request.get_json()
        query = data.get('query', '').strip()
        sentiment_filter = data.get('sentiment', 'all')
        sentiment_source = data.get('sentiment_source', 'vader')

        # Preprocess query
        if query:
            query_tokens = preprocessor.preprocess(query)
        else:
            query_tokens = []

        # Search
        results = inverted_index.search(
            query_tokens,
            sentiment_filter=sentiment_filter if sentiment_filter != 'all' else None,
            sentiment_source=sentiment_source
        )

        # Limit results to top 50
        results = results[:50]

        # Format results for JSON
        formatted_results = []
        for result in results:
            formatted_results.append({
                'product_name': result.get('product_name', 'N/A'),
                'product_price': result.get('product_price', 'N/A'),
                'rate': result.get('rate', 'N/A'),
                'review': result.get('review', 'N/A'),
                'summary': result.get('summary', 'N/A'),
                'sentiment': result.get('sentiment', 'N/A'),
                'vader_sentiment': result.get('vader_sentiment', 'N/A'),
                'vader_score': round(result.get('vader_score', 0), 3),
                'textblob_sentiment': result.get('textblob_sentiment', 'N/A'),
                'textblob_score': round(result.get('textblob_score', 0), 3)
            })

        return jsonify({
            'query': query,
            'query_tokens': query_tokens,
            'sentiment_filter': sentiment_filter,
            'sentiment_source': sentiment_source,
            'total_results': len(formatted_results),
            'results': formatted_results
        })

    except Exception as e:
        return jsonify({
            'error': f'Search error: {str(e)}'
        }), 500

@app.route('/stats')
def stats():
    """Get search engine statistics"""
    global inverted_index

    if inverted_index is None:
        return jsonify({
            'error': 'Search engine not initialized'
        }), 500

    # Calculate sentiment distribution
    sentiment_dist = {'positive': 0, 'negative': 0, 'neutral': 0}
    for doc in inverted_index.documents.values():
        sentiment = doc.get('vader_sentiment', 'neutral')
        sentiment_dist[sentiment] = sentiment_dist.get(sentiment, 0) + 1

    return jsonify({
        'total_documents': len(inverted_index.documents),
        'total_terms': len(inverted_index.index),
        'sentiment_distribution': sentiment_dist
    })

if __name__ == '__main__':
    # Load search engine
    if load_search_engine():
        print("\n" + "="*50)
        print("Sentiment-Based Product Review Search Engine")
        print("="*50)
        print("\nServer starting on http://127.0.0.1:5000")
        print("Press CTRL+C to quit\n")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\nFailed to load search engine.")
        print("Please run the Jupyter notebook 'sentiment_search_engine.ipynb' first.")
