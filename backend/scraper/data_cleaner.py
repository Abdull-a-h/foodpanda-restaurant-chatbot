# backend/scraper/data_cleaner.py

import pandas as pd
import numpy as np
import re
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class DataCleaner:
    def __init__(self):
        pass
    
    def find_best_deal(self, deals_str: str) -> str:
        """
        Parses a deal string to find the 'best' deal.
        Prioritizes percentage discounts, then amount discounts.
        """
        if pd.isna(deals_str) or deals_str == 'No deals listed':
            return 'No deals listed'

        deals = [d.strip() for d in deals_str.split('|')]
        
        best_deal = "No deals listed"
        highest_value = -1
        deal_type = 0 # 2 for percentage, 1 for amount, 0 for none

        for deal in deals:
            # Look for percentage discounts first (e.g., "50% off")
            percent_match = re.search(r'(\d+)% off', deal)
            if percent_match and deal_type <= 2:
                value = int(percent_match.group(1))
                if value > highest_value:
                    highest_value = value
                    best_deal = deal
                    deal_type = 2
                continue

            # If no better percentage deal, look for amount discounts (e.g., "Rs. 400 off")
            amount_match = re.search(r'Rs\.\s*([\d,]+)\s*off', deal)
            if amount_match and deal_type < 2:
                value = int(amount_match.group(1).replace(',', ''))
                if value > highest_value:
                    highest_value = value
                    best_deal = deal
                    deal_type = 1
        
        return best_deal if best_deal != "No deals listed" else deals[0] if deals else "No deals listed"

    def clean_restaurant_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess restaurant data"""
        df_clean = df.copy()
        
        # --- Handle potential missing columns from different scraping stages ---
        required_cols = ['id', 'name', 'rating', 'cuisine', 'delivery_time', 'delivery_fee', 
                         'address', 'minimum_order', 'top_items', 'reviews', 'available_deals',
                         'description', 'is_premium']
        for col in required_cols:
            if col not in df_clean.columns:
                df_clean[col] = 0 if 'order' in col or 'fee' in col else 'Not available'

        df_clean = df_clean.drop_duplicates(subset=['id'])
        df_clean['name'] = df_clean['name'].str.strip().str.title()
        df_clean['rating'] = pd.to_numeric(df_clean['rating'], errors='coerce').fillna(0).clip(0, 5)
        df_clean['delivery_time_min'] = df_clean['delivery_time'].apply(self.extract_delivery_time)
        df_clean['delivery_fee'] = pd.to_numeric(df_clean['delivery_fee'], errors='coerce').fillna(0)
        df_clean['minimum_order'] = pd.to_numeric(df_clean['minimum_order'], errors='coerce').fillna(0)
        
        # Fill NA for text fields before processing
        for col in ['cuisine', 'address', 'description', 'top_items', 'reviews', 'available_deals']:
             df_clean[col] = df_clean[col].fillna('Not available')

        # --- NEW: Add the best_deal column ---
        df_clean['best_deal'] = df_clean['available_deals'].apply(self.find_best_deal)
        
        df_clean['cuisine_list'] = df_clean['cuisine'].apply(lambda x: [c.strip() for c in x.split(',')])
        df_clean['search_text'] = df_clean.apply(self.create_search_text, axis=1)
        df_clean = df_clean.dropna(subset=['name', 'address'])
        
        logger.info(f"Cleaned data: {len(df_clean)} restaurants remaining")
        return df_clean
    
    def extract_delivery_time(self, time_str: str) -> int:
        if pd.isna(time_str): return 30
        numbers = re.findall(r'\d+', str(time_str))
        if numbers:
            return int(np.mean([int(n) for n in numbers]))
        return 30
    
    def create_search_text(self, row) -> str:
        """Create searchable text for embeddings, including the new fields."""
        text_parts = [
            f"Restaurant Name: {row['name']}",
            f"Cuisine: {row['cuisine']}",
            f"Rating: {row['rating']} stars",
            f"Address: {row['address']}",
            f"Description: {row['description']}",
            f"Popular Menu Items: {row.get('top_items', 'not listed')}",
            f"Customer Reviews: {row.get('reviews', 'not reviewed')}",
            f"Deals: {row.get('available_deals', 'No deals listed')}"
        ]
        return ' | '.join(text_parts)
    
    def save_cleaned_data(self, df: pd.DataFrame, filename: str = 'restaurants_cleaned.csv'):
        filepath = f'backend/data/processed/{filename}'
        df.to_csv(filepath, index=False)
        logger.info(f"Saved cleaned data to {filepath}")
        return filepath

# Usage
if __name__ == "__main__":
    # Load raw data from your new enriched file
    df = pd.read_csv('backend/data/raw/restaurants_fully_enriched.csv')
    
    # Clean data
    cleaner = DataCleaner()
    df_clean = cleaner.clean_restaurant_data(df)
    
    # Save cleaned data
    cleaner.save_cleaned_data(df_clean)