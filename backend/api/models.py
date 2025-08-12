# backend/api/models.py
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class HistoryMessage(BaseModel):
    role: str
    content: str

class ChatMessage(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    history: List[HistoryMessage] = []

class Restaurant(BaseModel):
    name: str
    cuisine: str
    rating: float
    delivery_time: str
    delivery_fee: float
    minimum_order: float
    address: str
    is_premium: bool = False
    available_deals: str = "No deals listed"
    top_items: str = "Not available"
    reviews: str = "Not available"
    best_deal: Optional[str] = "No deals listed" 
    similarity_score: Optional[float] = None

class ChatResponse(BaseModel):
    success: bool
    message: str
    restaurants: List[Restaurant]
    history: List[HistoryMessage]
    total_found: int
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    vector_store_stats: Dict[str, Any]