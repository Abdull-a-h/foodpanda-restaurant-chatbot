# frontend/app.py
import streamlit as st
import requests
import os
import re

st.set_page_config(page_title="Restaurant Guru", page_icon="🍔", layout="wide")
API_URL = os.getenv("API_URL", "http://localhost:8000")

def display_restaurant_card(restaurant_data):
    with st.expander(f"**{restaurant_data.get('name', 'N/A')}** - {restaurant_data.get('rating', 0)} ⭐"):
        if (best_deal := restaurant_data.get('best_deal', 'No deals listed')) and best_deal != 'No deals listed':
            st.success(f"🔥 **Top Deal:** {best_deal}")
        st.markdown(f"**Cuisine:** {restaurant_data.get('cuisine', 'N/A')}")
        st.markdown(f"**Address:** {restaurant_data.get('address', 'N/A')}")
        st.markdown(f"**Min. Order:** Rs. {restaurant_data.get('minimum_order', 0)}")
        
        if (all_deals := restaurant_data.get('available_deals')) and all_deals not in ['Not available', 'No deals listed']:
            st.markdown("**All Available Deals:**")
            for deal in all_deals.split('|'):
                st.markdown(f"- {deal.strip()}")
        
        # --- THE CRITICAL FIX ---
        # Split by the new pipe '|' separator
        if (top_items := restaurant_data.get('top_items')) and top_items != 'Not available':
            st.markdown("**Top Items:**")
            for item in top_items.split('|'):
                st.markdown(f"- {item.strip()}")
        
        if (reviews := restaurant_data.get('reviews')) and reviews != 'Not available':
             st.markdown(f"**Reviews:** *{reviews}*")

st.title("🍔 Restaurant Guru")
st.caption("Your friendly AI-powered guide to the best food in town!")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hi! What are you in the mood for today?"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "restaurants" in message and message["restaurants"]:
            for res in message["restaurants"]:
                display_restaurant_card(res)

if prompt := st.chat_input("Ask for pizza, burgers, deals..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    api_payload = {"message": prompt, "history": st.session_state.messages}
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("Guru is thinking... 🧐"):
            try:
                response = requests.post(f"{API_URL}/chat", json=api_payload, timeout=120)
                response.raise_for_status()
                data = response.json()
                st.session_state.messages = data.get("history", [])
                assistant_message = st.session_state.messages[-1]["content"] if st.session_state.messages else ""
                message_placeholder.markdown(assistant_message)
                if restaurants := data.get("restaurants"):
                    st.markdown("---")
                    for res in restaurants:
                        display_restaurant_card(res)
                if st.session_state.messages:
                    st.session_state.messages[-1]["restaurants"] = restaurants
            except requests.exceptions.RequestException as e:
                error_message = f"I'm having trouble connecting. Error: `{e}`"
                message_placeholder.error(error_message)
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.session_state.messages.append({"role": "assistant", "content": error_message})