# phase2_enrich_data.py

import pandas as pd
from bs4 import BeautifulSoup
import json
import re
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataEnricher:
    def __init__(self):
        self.base_csv_path = 'backend/data/raw/restaurants_base.csv'
        self.html_dir_path = 'backend/data/raw/html_details'
        self.output_csv_path = 'backend/data/raw/restaurants_fully_enriched.csv'

    def run_enrichment_process(self):
        logger.info("Starting Phase 2: Advanced Data Enrichment Process.")
        if not os.path.exists(self.base_csv_path):
            logger.error(f"Base CSV file not found at '{self.base_csv_path}'. Please run Phase 1 first.")
            return
        df = pd.read_csv(self.base_csv_path)
        logger.info(f"Loaded {len(df)} restaurants from base CSV.")
        enriched_data_list = []

        for index, row in df.iterrows():
            logger.info(f"Processing ({index + 1}/{len(df)}): {row['name']} (ID: {row['id']})")
            html_filepath = os.path.join(self.html_dir_path, f"{row['id']}.html")
            
            enriched_record = row.to_dict()
            if os.path.exists(html_filepath):
                with open(html_filepath, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                if len(html_content) > 200:
                    details = self.parse_details_from_html(html_content)
                    enriched_record.update(details)
                else:
                    logger.warning(f"HTML file for {row['name']} is empty.")
            else:
                logger.warning(f"HTML file not found for {row['name']}.")
            enriched_data_list.append(enriched_record)
        
        if enriched_data_list:
            final_df = pd.DataFrame(enriched_data_list)
            if 'full_url' in final_df.columns:
                final_df = final_df.drop(columns=['full_url'])
            
            all_cols = ['id', 'name', 'rating', 'cuisine', 'delivery_time', 'delivery_fee', 
                        'address', 'minimum_order', 'top_items', 'reviews', 'available_deals',
                        'description', 'is_premium']
            for col in all_cols:
                if col not in final_df.columns:
                    final_df[col] = 0 if 'order' in col else 'Not available'
            
            final_df = final_df[all_cols]
            final_df.to_csv(self.output_csv_path, index=False)
            logger.info(f"SUCCESS! Saved {len(final_df)} enriched records to '{self.output_csv_path}'.")
        else:
            logger.error("No data was enriched.")

    def parse_details_from_html(self, html_content: str) -> dict:
        details = {
            'address': 'Not available',
            'minimum_order': 0,
            'top_items': 'Not available',
            'reviews': 'Not available',
            'available_deals': 'No deals listed',
            'cuisine': '' # Initialize cuisine to be updated
        }
        soup = BeautifulSoup(html_content, 'html.parser')

        # --- 1. Extract from SEO Schema (Address and Reviews) ---
        script_tag_seo = soup.find('script', {'data-testid': 'restaurant-seo-schema', 'type': 'application/ld+json'})
        if script_tag_seo and script_tag_seo.string:
            try:
                schema_data = json.loads(script_tag_seo.string)
                if schema_data.get('@type') == 'Restaurant':
                    if 'address' in schema_data:
                        addr = schema_data['address']
                        details['address'] = f"{addr.get('streetAddress', '')}, {addr.get('addressLocality', '')}".strip(', ')
                    if 'reviews' in schema_data and schema_data['reviews']:
                        texts = [f"\"{r.get('reviewBody', '')}\" ({r.get('author', {}).get('name', 'user')})" for r in schema_data['reviews'][:3]]
                        details['reviews'] = " | ".join(texts)
            except (json.JSONDecodeError, AttributeError):
                logger.warning("Could not parse SEO JSON data.")

        # --- 2. Extract Minimum Order from the fees container ---
        fees_container = soup.find('button', {'data-testid': 'vendor-info-section-crd-container'})
        if fees_container and (tag := fees_container.find('span', string=re.compile(r'Min\. order'))) and (match := re.search(r'Rs\.\s*([\d,]+)', tag.text)):
            details['minimum_order'] = int(match.group(1).replace(',', ''))
            
        # --- 3. Extract ALL Cuisines from the characteristics list ---
        cuisine_list = []
        characteristics_list = soup.find('ul', class_='main-info__characteristics')
        if characteristics_list:
            cuisine_tags = characteristics_list.find_all('span')
            for tag in cuisine_tags:
                cuisine_list.append(tag.text.strip())
        if cuisine_list:
            details['cuisine'] = ", ".join(cuisine_list)

        # --- 4. Extract Top Menu Items with Smart Price Parsing ---
        menu_items = []
        dish_cards = soup.find_all('li', {'data-testid': 'menu-product'}, limit=15)
        for card in dish_cards:
            name_tag = card.find('span', {'data-testid': 'menu-product-name'})
            if not name_tag: continue
            name = name_tag.text.strip()
            
            price_str = ''
            # Find the main price element which might contain both discounted and original prices
            price_row_tag = card.find('div', class_='product-tile__price-row')
            if price_row_tag:
                current_price_tag = price_row_tag.find('p', {'data-testid': 'menu-product-price'})
                original_price_tag = price_row_tag.find('span', {'data-testid': 'menu-product-price-before-discount'})
                
                if current_price_tag and original_price_tag:
                    current_price = current_price_tag.contents[0].strip()
                    original_price = original_price_tag.text.strip()
                    price_str = f"(Discount: {current_price}, Original: {original_price})"
                elif current_price_tag:
                    price_str = f"({current_price_tag.text.strip()})"

            menu_items.append(f"{name} {price_str}")
        
        if menu_items:
            details['top_items'] = " | ".join(menu_items)

        # --- 5. Extract ALL Available Deals ---
        deals = []
        deals_container = soup.find('section', {'data-testid': 'offers-carousel-section'})
        if deals_container:
            for tile in deals_container.find_all('li', {'data-testid': 'offer-tile'}):
                if (title_tag := tile.find('h3')) and (desc_tag := tile.find('h4')):
                    deals.append(f"{title_tag.text.strip()}: {desc_tag.text.strip()}")
        
        if deals:
            details['available_deals'] = " | ".join(deals)
            
        return details

if __name__ == "__main__":
    enricher = DataEnricher()
    enricher.run_enrichment_process()