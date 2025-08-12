# backend/rag/vector_store.py
import os
from typing import List, Dict, Any
import pandas as pd
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec # Correct import
from dotenv import load_dotenv
import logging
import uuid

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class RestaurantVectorStore:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2', use_auth_token=None)
        self.dimension = 384
        
        # Initialize Pinecone using the new SDK
        pinecone_api_key = os.getenv('PINECONE_API_KEY')
        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY environment variable not set.")
            
        self.pc = Pinecone(api_key=pinecone_api_key)
        
        self.index_name = os.getenv('PINECONE_INDEX_NAME', 'restaurant-index')
        self.index = None
        self._setup_index()
    
    def _setup_index(self):
        """Setup Pinecone index"""
        try:
            # Check if index exists
            if self.index_name not in self.pc.list_indexes().names():
                # Create index if it doesn't exist
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud='aws', # Or your preferred cloud
                        region=os.getenv('PINECONE_ENVIRONMENT', 'us-east-1') # Use PINECONE_ENVIRONMENT for region
                    )
                )
                logger.info(f"Created new Pinecone index: {self.index_name}")
            
            # Connect to index
            self.index = self.pc.Index(self.index_name)
            logger.info(f"Connected to Pinecone index: {self.index_name}")
            
        except Exception as e:
            logger.error(f"Error setting up Pinecone index: {str(e)}")
            raise
    
    def add_restaurants(self, df: pd.DataFrame):
        """Add restaurant data to vector store"""
        try:
            # First, let's ensure the index is empty to avoid mixing old and new data structures.
            # This is safer for a development script.
            logger.info("Clearing existing data from the index to ensure clean upload...")
            self.index.delete(delete_all=True)
            logger.info("Index cleared.")

            vectors_to_upsert = []
            
            for _, row in df.iterrows():
                text = row['search_text']
                embedding = self.model.encode(text).tolist()
                
                # --- UPDATE THE METADATA DICTIONARY ---
                metadata = {
                    'name': str(row.get('name', '')),
                    'cuisine': str(row.get('cuisine', '')),
                    'rating': float(row.get('rating', 0.0)),
                    'delivery_time': str(row.get('delivery_time', 'N/A')),
                    'delivery_fee': float(row.get('delivery_fee', 0)),
                    'minimum_order': float(row.get('minimum_order', 0)),
                    'address': str(row.get('address', '')),
                    'is_premium': bool(row.get('is_premium', False)),
                    'available_deals': str(row.get('available_deals', 'No deals listed')),
                    'best_deal': str(row.get('best_deal', 'No deals listed')), # <-- ADD THIS LINE
                    'description': str(row.get('description', '')),
                    'top_items': str(row.get('top_items', 'Not available')),
                    'reviews': str(row.get('reviews', 'Not available')),
                    'search_text': text,
                    'delivery_time_min': int(row.get('delivery_time_min', 30))
                }
                
                vector_id = f"restaurant_{row['id']}_{uuid.uuid4().hex[:8]}"
                
                vectors_to_upsert.append({
                    'id': vector_id,
                    'values': embedding,
                    'metadata': metadata
                })
            
            batch_size = 100
            for i in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[i:i + batch_size]
                self.index.upsert(vectors=batch)
                logger.info(f"Upserted batch {i//batch_size + 1}/{len(vectors_to_upsert)//batch_size + 1}")
            
            logger.info(f"Successfully added {len(vectors_to_upsert)} restaurants to vector store")
            
        except Exception as e:
            logger.error(f"Error adding restaurants to vector store: {str(e)}")
            raise
    
    def search(self, query: str, top_k: int = 5, filters: Dict = None) -> List[Dict]:
        """Search for restaurants based on query"""
        try:
            query_embedding = self.model.encode(query).tolist()
            
            filter_dict = {}
            if filters:
                if 'min_rating' in filters:
                    filter_dict['rating'] = {'$gte': filters['min_rating']}
                if 'max_delivery_time' in filters:
                    filter_dict['delivery_time_min'] = {'$lte': filters['max_delivery_time']}
                if 'cuisine' in filters:
                    # Pinecone filter syntax for list contains any
                    filter_dict['cuisine'] = {'$in': filters['cuisine']}
            
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict if filter_dict else None
            )
            
            restaurants = []
            if 'matches' in results:
                for match in results['matches']:
                    restaurant = match['metadata']
                    restaurant['similarity_score'] = float(match['score'])
                    restaurants.append(restaurant)
            
            return restaurants
            
        except Exception as e:
            logger.error(f"Error searching vector store: {str(e)}")
            return []
    
    def get_stats(self) -> Dict:
        """Get index statistics"""
        try:
            stats = self.index.describe_index_stats()
            return {
                'total_vectors': stats.get('total_vector_count', 0),
                'dimension': stats.get('dimension', 0)
            }
        except Exception as e:
            logger.error(f"Error getting stats: {str(e)}")
            return {}

# Usage
if __name__ == "__main__":
    df = pd.read_csv('backend/data/processed/restaurants_cleaned.csv')
    vector_store = RestaurantVectorStore()
    vector_store.add_restaurants(df)
    results = vector_store.search("best pizza restaurants with good rating")
    print(f"Found {len(results)} results")
    for restaurant in results:
        print(f"- {restaurant['name']}: {restaurant['rating']} stars")