import pandas as pd
from bs4 import BeautifulSoup
import random
from typing import List, Dict, Any
import logging
import os
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FoodpandaScraper:
    def __init__(self):
        self.base_url = "https://www.foodpanda.pk"
    
    def generate_base_data_and_placeholders(self, limit: int = 400):
        """
        PHASE 1:
        Parses the local list HTML to get base data for all restaurants.
        Saves this to a CSV and creates empty HTML files for manual data capture.
        """
        # Create a directory to store the individual HTML files
        details_dir = 'backend/data/raw/html_details'
        os.makedirs(details_dir, exist_ok=True)
        logger.info(f"Created directory for HTML details at: {details_dir}")

        restaurants = self.parse_list_from_local_html()

        if not restaurants:
            logger.error("Could not parse any restaurants from the local HTML file. Aborting.")
            return

        logger.info(f"Successfully parsed {len(restaurants)} base restaurant records.")
        
        # Create an empty placeholder file for each restaurant
        for restaurant in restaurants:
            restaurant_id = restaurant.get('id')
            if restaurant_id and restaurant_id != 'N/A':
                filepath = os.path.join(details_dir, f"{restaurant_id}.html")
                # Create an empty file if it doesn't exist
                if not os.path.exists(filepath):
                    with open(filepath, 'w') as f:
                        f.write(f"<!-- Paste HTML for {restaurant['name']} here -->")
        
        logger.info(f"Created {len(restaurants)} placeholder HTML files in '{details_dir}'.")
        logger.info("ACTION REQUIRED: Please manually save the full HTML for each restaurant into its corresponding file.")

        # Save the base data to CSV
        self.save_to_csv(restaurants[:limit], filename='restaurants_base.csv')

    def parse_list_from_local_html(self, filepath: str = 'backend/data/raw/foodpanda_page.html') -> List[Dict]:
        if not os.path.exists(filepath):
            logger.error(f"Local file not found at '{filepath}'.")
            return []
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                page_source = f.read()
            soup = BeautifulSoup(page_source, 'html.parser')
            restaurant_tiles = soup.find_all('li', class_='vendor-tile-new-l')
            restaurants = [data for tile in restaurant_tiles if (data := self.extract_info_from_tile(tile))]
            return restaurants
        except Exception as e:
            logger.error(f"Error parsing local list HTML: {e}", exc_info=True)
            return []

    def extract_info_from_tile(self, tile: BeautifulSoup) -> Dict[str, Any]:
        name_tag = tile.find('div', class_='vendor-name')
        if not name_tag: return None
        name = name_tag['title'].strip()
        
        rating_tag = tile.find('span', class_='bds-c-rating__label-primary')
        rating = float(rating_tag.text) if rating_tag else 0.0

        cuisine, delivery_time, delivery_fee = 'General', 'N/A', 0
        info_rows, processed_rows = tile.find_all('div', class_='vendor-info-row-text'), set()
        for i, row in enumerate(info_rows):
            text = row.text.strip()
            if "min" in text: delivery_time, processed_rows = text, processed_rows | {i}
            elif "Rs." in text:
                if match := re.search(r'\d+', text): delivery_fee = int(match.group(0))
                processed_rows.add(i)
        for i, row in enumerate(info_rows):
            if i in processed_rows: continue
            if '$' not in (text := row.text.strip()):
                cuisine = text
                break
        
        link_tag = tile.find('a', attrs={'data-testid': re.compile(r'vendor-tile-new-link-.*')})
        url_path = link_tag['href'] if link_tag else None
        
        restaurant_id = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=6))
        if url_path and len(parts := url_path.split('/')) > 2:
            restaurant_id = parts[2]
        
        description = f"A restaurant named {name} serving {cuisine} cuisine."

        # We now include the full URL to make your manual step easier
        full_url = self.base_url + url_path if url_path else 'N/A'

        return {
            'id': restaurant_id, 'name': name, 'rating': rating, 'cuisine': cuisine,
            'delivery_time': delivery_time, 'delivery_fee': delivery_fee,
            'description': description, 'is_premium': rating > 4.7, 'full_url': full_url
        }
    
    def save_to_csv(self, restaurants: List[Dict], filename: str = 'restaurants.csv'):
        if not restaurants:
            logger.warning("No restaurant data to save.")
            return None
        df = pd.DataFrame(restaurants)
        os.makedirs('backend/data/raw', exist_ok=True)
        filepath = f'backend/data/raw/{filename}'
        df.to_csv(filepath, index=False)
        logger.info(f"Saved {len(restaurants)} base restaurant records to {filepath}")
        return df

if __name__ == "__main__":
    scraper = FoodpandaScraper()
    # This single function now performs all of Phase 1
    scraper.generate_base_data_and_placeholders()