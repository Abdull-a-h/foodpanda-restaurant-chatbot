# backend/api/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging
import os
from dotenv import load_dotenv
import pandas as pd

# Adjusted imports to be package-aware
from backend.api.models import ChatMessage, ChatResponse, HealthResponse, Restaurant, HistoryMessage
from backend.rag.retriever import RestaurantRAGRetriever
from backend.scraper.foodpanda_scraper import FoodpandaScraper
from backend.scraper.data_cleaner import DataCleaner


load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Restaurant Recommendation Chatbot",
    description="RAG-based chatbot for restaurant recommendations using Groq and Pinecone",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://localhost:8501"],  # React, Vite, Streamlit
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
rag_retriever: RestaurantRAGRetriever = None

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup"""
    global rag_retriever
    try:
        logger.info("Initializing RAG system...")
        rag_retriever = RestaurantRAGRetriever()
        logger.info("RAG system initialized successfully")
        
        await ensure_data_exists()
        
    except Exception as e:
        logger.error(f"FATAL: Error initializing RAG system: {str(e)}", exc_info=True)
        # In a real app, you might want the app to fail startup if this fails.
        # For this example, we'll let it run but it will be non-functional.
        rag_retriever = None

async def ensure_data_exists():
    """Ensure restaurant data exists in vector store"""
    if not rag_retriever:
        logger.warning("RAG retriever not available, skipping data check.")
        return
        
    try:
        processed_file = 'backend/data/processed/restaurants_cleaned.csv'
        
        stats = rag_retriever.vector_store.get_stats()
        if stats.get('total_vectors', 0) > 0:
            logger.info("Vector store already contains data. Startup check complete.")
            return

        logger.info("Vector store is empty. Checking for data files.")
        if not os.path.exists(processed_file):
            logger.info("No processed data found. Starting scraping process...")
            scraper = FoodpandaScraper()
            restaurants = scraper.scrape_restaurants(limit=50) # Using sample data fallback
            df = scraper.save_to_csv(restaurants)
            
            cleaner = DataCleaner()
            df_clean = cleaner.clean_restaurant_data(df)
            cleaner.save_cleaned_data(df_clean)
            
            logger.info("Scraping and cleaning complete. Adding data to vector store.")
            rag_retriever.vector_store.add_restaurants(df_clean)
        else:
            logger.info("Found processed data file. Loading into vector store.")
            df_clean = pd.read_csv(processed_file)
            rag_retriever.vector_store.add_restaurants(df_clean)
        
        logger.info("Data loading process finished.")
    
    except Exception as e:
        logger.error(f"Error during data initialization: {str(e)}", exc_info=True)

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Restaurant Recommendation Chatbot API",
        "version": "1.0.0",
        "endpoints": {
            "/chat": "POST - Get restaurant recommendations",
            "/health": "GET - Check system health",
            "/refresh-data": "POST - Refresh restaurant data"
        }
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    """Main chat endpoint, now with memory."""
    if not rag_retriever:
        raise HTTPException(status_code=503, detail="RAG system is not available.")
    
    try:
        logger.info(f"Processing chat message: '{message.message}' with history of {len(message.history)} items.")
        
        # Convert Pydantic history models to simple dicts for the retriever
        history_dicts = [h.dict() for h in message.history]
        
        result = rag_retriever.get_recommendations(message.message, history_dicts)
        
        if result['success']:
            restaurants_pydantic = [Restaurant(**r) for r in result['restaurants']]
            history_pydantic = [HistoryMessage(**h) for h in result['history']]
            
            return ChatResponse(
                success=True,
                message=result['recommendation'],
                restaurants=restaurants_pydantic,
                history=history_pydantic, # Send updated history back
                total_found=result['total_found']
            )
        else:
            return ChatResponse(
                success=False, message=result['recommendation'], restaurants=[],
                history=[HistoryMessage(**h) for h in result['history']], # Still return history on failure
                total_found=0, error=result.get('error')
            )
    
    except Exception as e:
        logger.error(f"Error processing chat message: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing your request: {str(e)}")

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    try:
        stats = {}
        if rag_retriever and rag_retriever.vector_store:
            stats = rag_retriever.vector_store.get_stats()
        
        return HealthResponse(
            status="healthy",
            vector_store_stats=stats
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            vector_store_stats={"error": str(e)}
        )

@app.post("/refresh-data")
async def refresh_data():
    """Refresh restaurant data by scraping again"""
    try:
        logger.info("Refreshing restaurant data...")
        
        # Scrape new data
        scraper = FoodpandaScraper()
        restaurants = scraper.scrape_restaurants(limit=100)
        df = scraper.save_to_csv(restaurants, filename='restaurants_refreshed.csv')
        
        # Clean data
        cleaner = DataCleaner()
        df_clean = cleaner.clean_restaurant_data(df)
        cleaner.save_cleaned_data(df_clean, filename='restaurants_cleaned_refreshed.csv')
        
        # Update vector store
        rag_retriever.vector_store.add_restaurants(df_clean)
        
        return {
            "success": True,
            "message": f"Successfully refreshed data with {len(df_clean)} restaurants",
            "total_restaurants": len(df_clean)
        }
    
    except Exception as e:
        logger.error(f"Error refreshing data: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error refreshing data: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)