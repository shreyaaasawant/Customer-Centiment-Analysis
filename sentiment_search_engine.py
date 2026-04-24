#!/usr/bin/env python
# coding: utf-8

# # Sentiment-Based Product Review Search Engine
# This notebook implements data preprocessing, sentiment analysis, and inverted index building for the search engine.

# In[1]:


# Install missing packages
get_ipython().run_line_magic('pip', 'install pandas numpy nltk textblob vaderSentiment')

# Import required libraries
import pandas as pd
import numpy as np
import re
import pickle
from collections import defaultdict
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings
warnings.filterwarnings('ignore')
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


# ## 1. Load and Explore Dataset

# In[2]:


# Load the dataset
df = pd.read_csv('sentimentanalysis.csv', encoding='latin1')

# Display basic information
print(f"Total entries in dataset: {len(df)}")
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names: {df.columns.tolist()}")
print(f"\nFirst few rows:")
df.head()


# In[3]:


# Check sentiment distribution
print("Sentiment distribution:")
print(df['Sentiment'].value_counts())
print(f"\nNull values per column:")
print(df.isnull().sum())


# In[4]:


# Sample 2000 entries (stratified by sentiment to maintain balance)
sample_size = 2000
df_sample = df.groupby('Sentiment', group_keys=False).apply(
    lambda x: x.sample(min(len(x), sample_size // df['Sentiment'].nunique()), random_state=42)
)

# Reset index
df_sample = df_sample.reset_index(drop=True)

print(f"\nSampled {len(df_sample)} entries")
print(f"\nSentiment distribution in sample:")
print(df_sample['Sentiment'].value_counts())


# ## 2. Text Preprocessing

# In[5]:


import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import nltk

# Download required NLTK data (only first time)
nltk.download('punkt')
nltk.download('punkt_tab')   # For NLTK ≥ 3.8
nltk.download('stopwords')


# In[6]:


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

# Initialize preprocessor
preprocessor = TextPreprocessor()

# Test preprocessing
sample_text = df_sample['Review'].iloc[0]
print(f"Original text: {sample_text}")
print(f"Preprocessed tokens: {preprocessor.preprocess(sample_text)}")


# In[7]:


# Apply preprocessing to all reviews
print("Preprocessing reviews...")
df_sample['processed_tokens'] = df_sample['Review'].apply(preprocessor.preprocess)
df_sample['processed_text'] = df_sample['processed_tokens'].apply(lambda x: ' '.join(x))

# Combine Review and Summary for better search
df_sample['combined_text'] = df_sample['Review'].fillna('') + ' ' + df_sample['Summary'].fillna('')
df_sample['combined_processed_tokens'] = df_sample['combined_text'].apply(preprocessor.preprocess)

print("Preprocessing completed!")
df_sample[['Review', 'processed_text', 'Sentiment']].head()


# ## 3. Sentiment Analysis

# In[8]:


class SentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    def analyze_vader(self, text):
        """Analyze sentiment using VADER"""
        scores = self.vader.polarity_scores(str(text))
        # Classify based on compound score
        if scores['compound'] >= 0.05:
            return 'positive', scores['compound']
        elif scores['compound'] <= -0.05:
            return 'negative', scores['compound']
        else:
            return 'neutral', scores['compound']

    def analyze_textblob(self, text):
        """Analyze sentiment using TextBlob"""
        blob = TextBlob(str(text))
        polarity = blob.sentiment.polarity

        if polarity > 0.1:
            return 'positive', polarity
        elif polarity < -0.1:
            return 'negative', polarity
        else:
            return 'neutral', polarity

# Initialize sentiment analyzer
sentiment_analyzer = SentimentAnalyzer()

# Apply sentiment analysis
print("Analyzing sentiments...")
df_sample[['vader_sentiment', 'vader_score']] = df_sample['combined_text'].apply(
    lambda x: pd.Series(sentiment_analyzer.analyze_vader(x))
)
df_sample[['textblob_sentiment', 'textblob_score']] = df_sample['combined_text'].apply(
    lambda x: pd.Series(sentiment_analyzer.analyze_textblob(x))
)

print("Sentiment analysis completed!")


# In[9]:


# Compare original sentiment with VADER and TextBlob
print("Comparison of sentiment labels:")
print(f"\nOriginal sentiment distribution:")
print(df_sample['Sentiment'].value_counts())
print(f"\nVADER sentiment distribution:")
print(df_sample['vader_sentiment'].value_counts())
print(f"\nTextBlob sentiment distribution:")
print(df_sample['textblob_sentiment'].value_counts())

# Show examples
df_sample[['Review', 'Sentiment', 'vader_sentiment', 'vader_score', 'textblob_sentiment', 'textblob_score']].head(10)


# ## 4. Build Inverted Index

# In[10]:


class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.documents = {}

    def build_index(self, df):
        """Build inverted index from dataframe"""
        print("Building inverted index...")

        for idx, row in df.iterrows():
            # Store document
            self.documents[idx] = {
                'product_name': row['product_name'],
                'product_price': row['product_price'],
                'rate': row['Rate'],
                'review': row['Review'],
                'summary': row['Summary'],
                'sentiment': row['Sentiment'],
                'vader_sentiment': row['vader_sentiment'],
                'vader_score': row['vader_score'],
                'textblob_sentiment': row['textblob_sentiment'],
                'textblob_score': row['textblob_score']
            }

            # Add tokens to index
            tokens = row['combined_processed_tokens']
            for token in tokens:
                self.index[token].add(idx)

        print(f"Index built with {len(self.index)} unique terms")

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
        if sentiment_filter:
            sentiment_key = f'{sentiment_source}_sentiment'
            result_docs = {
                doc_id for doc_id in result_docs 
                if self.documents[doc_id][sentiment_key] == sentiment_filter
            }

        # Return documents
        return [self.documents[doc_id] for doc_id in result_docs]

    def save(self, filepath):
        """Save index to file"""
        # Convert sets to lists for serialization
        index_serializable = {k: list(v) for k, v in self.index.items()}
        data = {
            'index': index_serializable,
            'documents': self.documents
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Index saved to {filepath}")

    def load(self, filepath):
        """Load index from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        # Convert lists back to sets
        self.index = defaultdict(set, {k: set(v) for k, v in data['index'].items()})
        self.documents = data['documents']
        print(f"Index loaded from {filepath}")

# Build inverted index
inverted_index = InvertedIndex()
inverted_index.build_index(df_sample)


# In[11]:


# Test the search functionality
test_query = "good quality product"
test_tokens = preprocessor.preprocess(test_query)

print(f"Test query: '{test_query}'")
print(f"Processed tokens: {test_tokens}")
print("\n--- All results ---")
results = inverted_index.search(test_tokens)
print(f"Found {len(results)} results")
for i, result in enumerate(results[:5]):
    print(f"\n{i+1}. Product: {result['product_name'][:50]}...")
    print(f"   Review: {result['review'][:80]}...")
    print(f"   Sentiment: {result['vader_sentiment']} (VADER), {result['textblob_sentiment']} (TextBlob)")


# In[12]:


# Test with sentiment filter
print("\n--- Positive results only ---")
positive_results = inverted_index.search(test_tokens, sentiment_filter='positive', sentiment_source='vader')
print(f"Found {len(positive_results)} positive results")
for i, result in enumerate(positive_results[:3]):
    print(f"\n{i+1}. Product: {result['product_name'][:50]}...")
    print(f"   Review: {result['review'][:80]}...")
    print(f"   Sentiment: {result['vader_sentiment']}")

print("\n--- Negative results only ---")
negative_results = inverted_index.search(test_tokens, sentiment_filter='negative', sentiment_source='vader')
print(f"Found {len(negative_results)} negative results")
for i, result in enumerate(negative_results[:3]):
    print(f"\n{i+1}. Product: {result['product_name'][:50]}...")
    print(f"   Review: {result['review'][:80]}...")
    print(f"   Sentiment: {result['vader_sentiment']}")


# In[13]:


# Save the inverted index and preprocessor
inverted_index.save('inverted_index.pkl')

# Save the preprocessor
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

print("\nAll data saved successfully!")


# ## 5. Statistics and Insights

# In[14]:


# Display some statistics
print("=== Search Engine Statistics ===")
print(f"Total documents indexed: {len(inverted_index.documents)}")
print(f"Total unique terms: {len(inverted_index.index)}")
print(f"\nSentiment distribution (VADER):")
print(df_sample['vader_sentiment'].value_counts())

# Most common terms
term_frequencies = [(term, len(docs)) for term, docs in inverted_index.index.items()]
term_frequencies.sort(key=lambda x: x[1], reverse=True)
print("\nTop 20 most common terms:")
for term, freq in term_frequencies[:20]:
    print(f"{term}: {freq}")

