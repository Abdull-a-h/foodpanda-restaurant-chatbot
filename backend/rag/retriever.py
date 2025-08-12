# backend/rag/retriever.py

import os
from typing import List, Dict, Any, Tuple
from groq import Groq
from .vector_store import RestaurantVectorStore
import logging
import json

logger = logging.getLogger(__name__)

class RestaurantRAGRetriever:
    def __init__(self):
        self.groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
        self.vector_store = RestaurantVectorStore()
        self.memory_window_size = 7 * 2

    def extract_preferences(self, user_query: str, history: List[Dict]) -> Dict:
        
        system_prompt = """
        You are an expert at extracting structured data from a user's message about restaurants.
        Focus ONLY on the user's NEWEST message. Use the conversation HISTORY for context if needed (e.g., if they say "something cheaper").
        
        Extract the following fields into a JSON object:
        - search_query: A simple, clean search query for a vector database. E.g., "good pasta", "cheap burgers", "fancy pakistani food". This should be your best interpretation of what the user is looking for.
        - min_rating: A minimum rating from 1 to 5 if mentioned (e.g., "at least 4 stars" -> 4.0).
        - budget_conscious: boolean true if the user mentions "cheap", "affordable", "budget", "low price".
        
        Return ONLY the JSON object. Example:
        User Message: "I want a great pizza place, at least 4.5 stars"
        {
          "search_query": "great pizza place",
          "min_rating": 4.5,
          "budget_conscious": false
        }
        """
        
        messages_payload = [{"role": "system", "content": system_prompt}]
        if history:
             messages_payload.append({"role": "system", "content": f"CONVERSATION HISTORY:\n{json.dumps(history, indent=2)}"})
        messages_payload.append({"role": "user", "content": f"NEWEST MESSAGE: {user_query}"})
        
        try:
            response = self.groq_client.chat.completions.create(
                model="llama3-8b-8192",
                messages=messages_payload,
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            
            preferences = json.loads(response.choices[0].message.content)
            return preferences
        except Exception as e:
            logger.error(f"Error extracting preferences: {str(e)}")
            return {"search_query": user_query, "min_rating": None, "budget_conscious": False}

    def build_search_filters(self, preferences: Dict) -> Dict:
       
        filters = {}
        if preferences.get('min_rating'):
            filters['rating'] = {'$gte': float(preferences['min_rating'])}
        return filters

    def retrieve_restaurants(self, query: str, history: List[Dict], top_k: int = 10) -> List[Dict]:
        
        try:
            preferences = self.extract_preferences(query, history)
            logger.info(f"Extracted preferences: {preferences}")
            
            search_query = preferences.get("search_query", query)
            filters = self.build_search_filters(preferences)
            restaurants = self.vector_store.search(search_query, top_k=top_k, filters=filters)
            
            if preferences.get('budget_conscious'):
                restaurants = sorted(restaurants, key=lambda r: r['delivery_fee'] + r['minimum_order'])
            
            return restaurants
        except Exception as e:
            logger.error(f"Error retrieving restaurants: {str(e)}")
            return []
            
    def generate_recommendation(self, query: str, history: List[Dict], restaurants: List[Dict]) -> str:
        if not restaurants:
            return "I'm sorry, I couldn't find any restaurants that seem to be a good match for that. Could you try rephrasing or asking for something else?"

        restaurant_context = []
        for i, r in enumerate(restaurants[:5], 1):
            context = (
                f"{i}. {r.get('name', 'N/A')}:\n"
                f"   - Cuisine: {r.get('cuisine', 'N/A')}\n"
                f"   - Rating: {r.get('rating', 0)}/5 stars\n"
                f"   - Key Info: {r.get('description', 'No description')}\n"
                f"   - Top Items: {r.get('top_items', 'Not listed')}\n"
                f"   - Deals: {r.get('available_deals', 'None')}\n"
            )
            restaurant_context.append(context)
        context_text = "\n".join(restaurant_context)
        
        system_prompt = f"""
        You are a friendly, enthusiastic restaurant recommendation assistant from Islamabad.
        Your goal is to have a natural, helpful conversation.
        - Analyze the user's NEWEST query in the context of the CONVERSATION HISTORY.
        - Use the provided RESTAURANT DATA to answer the user's question.
        - Your answer MUST BE BASED ONLY on the RESTAURANT DATA provided. Do not invent restaurants.
        - Keep your response conversational and concise. Recommend 1-3 top options and explain WHY they are a good match.
        - If the user asks for something specific like "Mutton Rosh", and you see a restaurant that has "Mutton Rosh" in its Top Items, you MUST recommend that restaurant.

        RESTAURANT DATA:
        {context_text}
        """
        
        messages_payload = [{"role": "system", "content": system_prompt}]
        messages_payload.extend(history)
        messages_payload.append({"role": "user", "content": query})
        
        try:
            response = self.groq_client.chat.completions.create(
                model="llama3-8b-8192",
                messages=messages_payload,
                temperature=0.7,
                max_tokens=800
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating recommendation: {str(e)}")
            return "I found some great options for you!"

    def get_recommendations(self, user_query: str, history: List[Dict]) -> Dict[str, Any]:
        """Main method to get recommendations, with corrected data handling."""
        try:
            trimmed_history = history[-(self.memory_window_size):]

            restaurants = self.retrieve_restaurants(user_query, trimmed_history)
            recommendation = self.generate_recommendation(user_query, trimmed_history, restaurants)
            
            updated_history = trimmed_history + [
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": recommendation},
            ]
            

            processed_restaurants = []
            for r in restaurants[:5]:
                r['available_deals'] = r.get('available_deals', 'No deals listed')
                r['top_items'] = r.get('top_items', 'Not available')
                r['reviews'] = r.get('reviews', 'Not available')
                r['is_premium'] = r.get('is_premium', False)
                processed_restaurants.append(r)

            return {
                'success': True,
                'recommendation': recommendation,
                'restaurants': processed_restaurants,
                'history': updated_history,
                'total_found': len(restaurants)
            }
        except Exception as e:
            logger.error(f"Error getting recommendations: {str(e)}", exc_info=True)
            return {
                'success': False, 'error': str(e), 'recommendation': "Sorry, an error occurred.",
                'restaurants': [], 'history': history, 'total_found': 0
            }