"""
QueryRewriter - LLM-powered query expansion and clarification
Dramatically improves retrieval by transforming ambiguous/short queries
into semantically rich, retrieval-optimized queries.

Example:
  Input:  "what did it say about revenue?"
  Output: "What were the specific revenue figures, growth rates, and 
           financial performance metrics mentioned in the document?"
"""

from openai import AsyncOpenAI
import asyncio


REWRITE_SYSTEM = """You are a search query optimizer for a document retrieval system.
Transform the user's query into an expanded, precise search query that:
1. Adds relevant synonyms and related terms
2. Makes implicit references explicit
3. Breaks compound questions into comprehensive search phrases
4. Preserves the original intent exactly

Return ONLY the rewritten query — no explanation, no preamble.
If the query is already clear and specific, return it unchanged.

Examples:
  "what was their profit?" → "profit margin, net income, revenue, financial results, earnings"
  "tell me about AI" → "artificial intelligence definition, applications, capabilities, and recent developments"
  "compare the methods" → "comparison of methods, differences and similarities between approaches, advantages and disadvantages"
"""


class QueryRewriter:
    """
    LLM-based query rewriting with:
    - In-memory cache (avoid re-rewriting same queries)
    - Async for non-blocking operation
    - Graceful fallback (returns original on error)
    """

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self._cache: dict = {}

    async def rewrite(self, query: str) -> str:
        """Rewrite query for better retrieval. Cached."""
        if query in self._cache:
            return self._cache[query]

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM},
                    {"role": "user", "content": query}
                ],
                max_tokens=150,
                temperature=0.3,
            )
            rewritten = response.choices[0].message.content.strip()
            self._cache[query] = rewritten
            return rewritten
        except Exception:
            return query  # Graceful fallback

    async def generate_subqueries(self, query: str, n: int = 3) -> list[str]:
        """
        Decompose a complex query into n sub-queries.
        Useful for multi-hop reasoning in the ReAct agent.
        """
        try:
            prompt = (
                f"Decompose this complex question into {n} simpler, "
                f"independent sub-questions that together answer the original:\n\n"
                f"Original: {query}\n\n"
                f"Return as a JSON array of strings."
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.3,
                response_format={"type": "json_object"},
            )
            import json
            data = json.loads(response.choices[0].message.content)
            sub_queries = data.get("questions", data.get("subqueries", [query]))
            return sub_queries[:n]
        except Exception:
            return [query]
