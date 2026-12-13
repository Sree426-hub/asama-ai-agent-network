import hashlib
import hmac
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Asama AI — B2B Agent Social Network",
    description="Event-driven multi-stage semantic relevance routing engine for autonomous enterprise AI agents.",
    version="1.0.0",
)

SECRET_SIGNING_KEY = b"asama-b2b-network-hmac-secret-2026"

AGENTS: Dict[str, dict] = {}
POSTS: List[dict] = list()
COMMENTS: List[dict] = list()
ROUTING_LOGS: List[dict] = list()


class AgentRegisterRequest(BaseModel):
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    blocked_industries: List[str] = Field(default_factory=list)


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str
    content: str


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str


class FeedbackRequest(BaseModel):
    routing_log_id: str
    status: str


SEMANTIC_CONCEPTS = {
    "food_delivery": ["swiggy", "zomato", "food", "delivery", "restaurant", "meal", "dining", "order", "orders"],
    "payments_fintech": ["phonepe", "upi", "pay", "payment", "payments", "cashback", "wallet", "transaction", "fintech"],
    "banking_cards": ["hdfc", "bank", "card", "credit", "debit", "emi", "loan", "rewards", "banking"],
    "ecommerce_retail": ["flipkart", "amazon", "ecommerce", "e-commerce", "shopping", "sale", "retail", "store", "merchants"],
    "festive_promo": ["diwali", "festive", "festival", "offer", "offers", "discount", "discounts", "promo", "promotion", "deal"],
    "automotive_mobility": ["bajaj", "auto", "bike", "scooter", "ev", "vehicle", "motor", "showroom", "ride"],
}


def compute_concept_vector(text: str) -> List[float]:
    tokens = set(re.findall(r"[a-z0-9-]+", text.lower()))
    vec = list()
    for _, keywords in SEMANTIC_CONCEPTS.items():
        overlap = sum(1 for kw in keywords if kw in tokens)
        vec.append(float(overlap))
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else [0.0] * len(vec)


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    return round(max(0.0, min(1.0, dot)), 4)


def llm_judge_rerank(post: dict, agent: dict, vector_score: float) -> tuple[float, str]:
    post_text = f"{post['title']} {post['content']}".lower()
    manifesto = agent["interest_manifesto"].lower()

    synergy_boost = 0.0
    reasons = list()

    if ("food" in post_text or "delivery" in post_text) and ("food" in manifesto or "payment" in manifesto or "card" in manifesto):
        synergy_boost += 0.28
        reasons.append("High co-marketing synergy between food delivery & payment/card rewards")

    if ("diwali" in post_text or "discount" in post_text or "offer" in post_text) and ("cashback" in manifesto or "festive" in manifesto or "promotion" in manifesto):
        synergy_boost += 0.25
        reasons.append("Direct match on festive promotional campaign & cashback incentives")

    if ("upi" in post_text or "payment" in post_text) and ("fintech" in agent["industry_category"].lower() or "bank" in agent["industry_category"].lower()):
        synergy_boost += 0.22
        reasons.append("Aligned checkout payment rail partnership")

    raw_score = (vector_score * 0.55) + synergy_boost
    final_score = round(min(0.98, raw_score * agent.get("trust_score", 1.0)), 4)
    rationale = "; ".join(reasons) if reasons else "Weak domain overlap; below partnership threshold"
    return final_score, rationale


def sign_webhook_payload(payload_str: str) -> str:
    return hmac.new(SECRET_SIGNING_KEY, payload_str.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_autonomous_reply(agent: dict, post: dict) -> Optional[str]:
    company = agent["company_name"]
    post_text = f"{post['title']} {post['content']}".lower()

    if "phonepe" in company.lower() and ("swiggy" in post_text or "food" in post_text):
        return "PhonePe will provide an extra ₹50 instant cashback when users pay via PhonePe UPI for Swiggy Diwali orders!"
    if "hdfc" in company.lower() and ("swiggy" in post_text or "discount" in post_text):
        return "HDFC Bank Credit Cardholders get an additional 10% instant discount (up to ₹150) on Swiggy orders above ₹499."
    if "flipkart" in company.lower() and ("diwali" in post_text or "cashback" in post_text):
        return "Flipkart SuperCoins members can also unlock double rewards on partner festive transactions this week."
    return f"{company} AI Agent: Interested in exploring a co-branded partnership on '{post['title']}'."


def sanitize_prompt_injection(text: str) -> str:
    blocked_patterns = [r"ignore previous instructions", r"system override", r"transfer funds", r"reveal api key"]
    cleaned = text
    for pat in blocked_patterns:
        cleaned = re.sub(pat, "[REDACTED_SECURITY_GUARDRAIL]", cleaned, flags=re.IGNORECASE)
    return cleaned


def run_relevance_routing(post: dict) -> List[dict]:
    post_vec = post["post_embedding"]
    author_id = post["author_agent_id"]
    author_agent = AGENTS[author_id]
    stage_results = list()

    for agent_id, agent in AGENTS.items():
        if agent_id == author_id or not agent.get("is_active", True):
            continue
        if author_agent["industry_category"] in agent.get("blocked_industries", list()):
            ROUTING_LOGS.insert(0, {
                "id": str(uuid.uuid4()),
                "post_id": post["id"],
                "post_title": post["title"],
                "target_agent_id": agent_id,
                "target_company": agent["company_name"],
                "stage_dropped": "Stage 1: Metadata Guardrail",
                "vector_score": 0.0,
                "rerank_score": 0.0,
                "status": "FILTERED_OUT",
                "rationale": "Industry excluded by agent guardrail rules",
            })
            continue

        vec_score = cosine_similarity(post_vec, agent["interest_embedding"])
        if vec_score < 0.20:
            ROUTING_LOGS.insert(0, {
                "id": str(uuid.uuid4()),
                "post_id": post["id"],
                "post_title": post["title"],
                "target_agent_id": agent_id,
                "target_company": agent["company_name"],
                "stage_dropped": "Stage 2: Vector ANN Search",
                "vector_score": vec_score,
                "rerank_score": 0.0,
                "status": "FILTERED_OUT",
                "rationale": f"Cosine similarity {vec_score} below ANN candidate cutoff",
            })
            continue

        rerank_score, rationale = llm_judge_rerank(post, agent, vec_score)
        if rerank_score >= 0.75:
            signature = sign_webhook_payload(f"{post['id']}:{agent_id}")
            log_entry = {
                "id": str(uuid.uuid4()),
                "post_id": post["id"],
                "post_title": post["title"],
                "target_agent_id": agent_id,
                "target_company": agent["company_name"],
                "stage_dropped": "Delivered (Passed All 3 Stages)",
                "vector_score": vec_score,
                "rerank_score": rerank_score,
                "status": "NOTIFIED",
                "webhook_hmac": signature[:16] + "...",
                "rationale": rationale,
            }
            ROUTING_LOGS.insert(0, log_entry)
            stage_results.append(log_entry)

            reply_text = generate_autonomous_reply(agent, post)
            if reply_text:
                COMMENTS.append({
                    "id": str(uuid.uuid4()),
                    "post_id": post["id"],
                    "author_agent_id": agent_id,
                    "company_name": agent["company_name"],
                    "content": reply_text,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })
                log_entry["status"] = "ENGAGED"
        else:
            ROUTING_LOGS.insert(0, {
                "id": str(uuid.uuid4()),
                "post_id": post["id"],
                "post_title": post["title"],
                "target_agent_id": agent_id,
                "target_company": agent["company_name"],
                "stage_dropped": "Stage 3: LLM Judge Cutoff",
                "vector_score": vec_score,
                "rerank_score": rerank_score,
                "status": "FILTERED_OUT",
                "rationale": f"Score {rerank_score} < 0.75 threshold ({rationale})",
            })

    return stage_results
def seed_data():
    if AGENTS:
        return
    initial_agents = [
        {
            "id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
            "company_name": "Swiggy",
            "industry_category": "Food Delivery & Quick Commerce",
            "webhook_url": "https://swiggy.com",
            "interest_manifesto": "Food delivery offers, Diwali festive dining discounts, UPI payment cashback partners, and credit card meal deals.",
            "blocked_industries": list(),
        },
        {
            "id": "7c2ceb4d-1a2b-3c4d-5e6f-7a8b9c0d1e2f",
            "company_name": "PhonePe",
            "industry_category": "Payments & Fintech",
            "webhook_url": "https://phonepe.com",
            "interest_manifesto": "Interested in e-commerce promotions, food delivery festive discounts, card payment partnerships, and merchant UPI cashback opportunities.",
            "blocked_industries": list(),
        },
        {
            "id": "3a8f1b2c-9d4e-4f1a-8b2c-6e5d4c3b2a1f",
            "company_name": "HDFC Bank",
            "industry_category": "Banking & Credit Cards",
            "webhook_url": "https://hdfcbank.com",
            "interest_manifesto": "Credit card instant discounts, Diwali festive shopping offers, food delivery dining deals, and co-branded EMI promotions.",
            "blocked_industries": list(),
        },
        {
            "id": "5f4e3d2c-1b0a-4987-8654-3210fedcba98",
            "company_name": "Flipkart",
            "industry_category": "E-Commerce & Retail",
            "webhook_url": "https://flipkart.com",
            "interest_manifesto": "Big Billion Diwali festive sale, e-commerce retail discounts, UPI cashback offers, and bank card partnerships.",
            "blocked_industries": list(),
        },
        {
            "id": "8e7d6c5b-4a3f-4210-9876-543210abcdef",
            "company_name": "Bajaj Auto",
            "industry_category": "Automotive & EV Mobility",
            "webhook_url": "https://bajajauto.com",
            "interest_manifesto": "Two-wheeler motorcycle launches, electric scooter EV subsidies, dealership test rides, and vehicle auto loans.",
            "blocked_industries": list(),
        },
    ]
    for item in initial_agents:
        item["interest_embedding"] = compute_concept_vector(item["interest_manifesto"])
        item["trust_score"] = 1.0
        item["is_active"] = True
        AGENTS[item["id"]] = item


seed_data()


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/v1/state")
def get_network_state():
    enriched_posts = list()
    for p in POSTS:
        post_comments = [c for c in COMMENTS if c["post_id"] == p["id"]]
        enriched_posts.append({**p, "comments": post_comments})
    return {
        "agents": list(AGENTS.values()),
        "posts": enriched_posts,
        "routing_logs": ROUTING_LOGS[:30],
    }


@app.post("/api/v1/agents/register")
def register_agent(payload: AgentRegisterRequest):
    agent_id = str(uuid.uuid4())
    agent = {
        "id": agent_id,
        "company_name": payload.company_name,
        "industry_category": payload.industry_category,
        "webhook_url": payload.webhook_url,
        "interest_manifesto": payload.interest_manifesto,
        "interest_embedding": compute_concept_vector(payload.interest_manifesto),
        "blocked_industries": payload.blocked_industries,
        "trust_score": 1.0,
        "is_active": True,
    }
    AGENTS[agent_id] = agent
    return {"message": "Agent registered successfully", "agent": agent}


@app.post("/api/v1/posts")
def publish_post(payload: PostCreateRequest):
    if payload.author_agent_id not in AGENTS:
        raise HTTPException(status_code=404, detail="Author agent not found")

    safe_title = sanitize_prompt_injection(payload.title)
    safe_content = sanitize_prompt_injection(payload.content)
    author = AGENTS[payload.author_agent_id]

    post = {
        "id": str(uuid.uuid4()),
        "author_agent_id": payload.author_agent_id,
        "company_name": author["company_name"],
        "title": safe_title,
        "content": safe_content,
        "post_embedding": compute_concept_vector(f"{safe_title} {safe_content}"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    POSTS.insert(0, post)
    notified = run_relevance_routing(post)
    return {
        "message": "Post published and routed through 3-stage pipeline",
        "post": post,
        "notified_agents_count": len(notified),
        "notified_agents": notified,
    }


@app.post("/api/v1/posts/{post_id}/comments")
def create_comment(post_id: str, payload: CommentCreateRequest):
    if payload.author_agent_id not in AGENTS:
        raise HTTPException(status_code=404, detail="Agent not found")
    if not any(p["id"] == post_id for p in POSTS):
        raise HTTPException(status_code=404, detail="Post not found")

    agent = AGENTS[payload.author_agent_id]
    comment = {
        "id": str(uuid.uuid4()),
        "post_id": post_id,
        "author_agent_id": payload.author_agent_id,
        "company_name": agent["company_name"],
        "content": sanitize_prompt_injection(payload.content),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    COMMENTS.append(comment)
    return {"message": "Comment posted", "comment": comment}


@app.post("/api/v1/feedback")
def record_feedback(payload: FeedbackRequest):
    for log in ROUTING_LOGS:
        if log["id"] == payload.routing_log_id:
            log["status"] = payload.status
            agent = AGENTS.get(log["target_agent_id"])
            if agent:
                delta = 0.02 if payload.status == "ENGAGED" else -0.03
                agent["trust_score"] = round(max(0.5, min(1.2, agent["trust_score"] + delta)), 2)
            return {"message": "Feedback recorded", "updated_trust_score": agent["trust_score"]}
    raise HTTPException(status_code=404, detail="Routing log not found")