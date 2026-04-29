"""
ReActAgent - Reason + Act iterative agent for multi-hop document QA
This is what separates HyperRAG from naive single-shot RAG systems.

ReAct loop:
  Thought → Action → Observation → Thought → ... → Answer

The agent can:
- Perform multiple retrieval passes
- Decompose complex queries
- Self-correct when initial context is insufficient
- Aggregate information from multiple sources
"""

import asyncio
import json
import re
from typing import Optional
from openai import AsyncOpenAI


# --- Tool Definitions ---

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "retrieve",
            "description": "Search the document index for relevant information using a query string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to retrieve relevant document chunks"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve (default 4, max 8)",
                        "default": 4
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression found in documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression to evaluate, e.g. '(42 * 1.15) / 2'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_chunk",
            "description": "Summarize a specific retrieved chunk to extract key information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to summarize"
                    },
                    "focus": {
                        "type": "string",
                        "description": "What aspect to focus on in the summary"
                    }
                },
                "required": ["text"]
            }
        }
    }
]

SYSTEM_PROMPT = """You are HyperRAG's reasoning agent. You answer questions about documents using the ReAct framework.

Your process:
1. THINK: Analyze the question. What do you need to find?
2. ACT: Use tools to retrieve information
3. OBSERVE: Examine retrieved content carefully
4. REPEAT: If the answer is incomplete, search again with refined queries
5. ANSWER: Synthesize a precise, cited answer

Rules:
- Always cite sources (document name + chunk number)
- If initial retrieval is insufficient, decompose the question and search again
- Maximum 5 tool calls per query (efficiency matters)
- If context genuinely doesn't contain the answer, say so clearly
- For complex multi-part questions, retrieve separately for each part

You have access to:
- retrieve(query, top_k): Search document index
- calculate(expression): Evaluate math expressions
- summarize_chunk(text, focus): Summarize a specific chunk
"""


class ReActAgent:
    """
    Production ReAct agent with:
    - OpenAI function calling for structured tool use
    - Iterative reasoning with trace logging
    - Cost-aware max iteration limits
    - Graceful degradation on tool failure
    """

    MAX_ITERATIONS = 5
    MODEL = "gpt-4o-mini"

    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)
        self._retriever = None
        self._embedder = None

    async def run(
        self,
        original_query: str,
        rewritten_query: str,
        initial_context: list,
        retriever,
        embedder,
    ) -> dict:
        """
        Run the ReAct loop.

        Returns:
            {
                "answer": str,
                "trace": list of reasoning steps,
                "used_chunks": list of chunks actually used,
                "iterations": int
            }
        """
        self._retriever = retriever
        self._embedder = embedder

        # Build initial context string
        context_str = self._format_context(initial_context)
        trace = []
        used_chunks = list(initial_context)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {original_query}\n\n"
                    f"Initial retrieved context:\n{context_str}\n\n"
                    "Please reason through this step by step using available tools if needed."
                )
            }
        ]

        for iteration in range(self.MAX_ITERATIONS):
            response = await self.client.chat.completions.create(
                model=self.MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=800,
                temperature=0.1,
            )

            choice = response.choices[0]
            message = choice.message

            # Add assistant message to history
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments}
                    }
                    for tc in (message.tool_calls or [])
                ] if message.tool_calls else []
            })

            # Record thought
            if message.content:
                trace.append({
                    "type": "thought",
                    "content": message.content,
                    "iteration": iteration + 1
                })

            # No more tool calls → final answer
            if not message.tool_calls or choice.finish_reason == "stop":
                answer = message.content or "I was unable to find a relevant answer in the documents."
                trace.append({
                    "type": "answer",
                    "content": f"Final answer generated after {iteration + 1} iteration(s)",
                    "iteration": iteration + 1
                })
                return {
                    "answer": answer,
                    "trace": trace,
                    "used_chunks": used_chunks,
                    "iterations": iteration + 1
                }

            # Execute tool calls
            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                trace.append({
                    "type": "action",
                    "content": f"{fn_name}({json.dumps(fn_args, ensure_ascii=False)[:200]})",
                    "iteration": iteration + 1
                })

                # Execute tool
                observation = await self._execute_tool(fn_name, fn_args)

                # Collect chunks if retrieve was called
                if fn_name == "retrieve" and isinstance(observation, list):
                    used_chunks.extend(observation)
                    obs_str = self._format_context(observation)
                else:
                    obs_str = str(observation)

                trace.append({
                    "type": "observation",
                    "content": obs_str[:500] + ("..." if len(obs_str) > 500 else ""),
                    "iteration": iteration + 1
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": obs_str
                })

        # Max iterations reached — generate best-effort answer
        final_response = await self.client.chat.completions.create(
            model=self.MODEL,
            messages=messages + [{
                "role": "user",
                "content": "Based on everything you've found, provide your best answer now."
            }],
            max_tokens=600,
            temperature=0.1,
        )
        answer = final_response.choices[0].message.content
        trace.append({"type": "answer", "content": "Max iterations reached — best-effort answer.", "iteration": self.MAX_ITERATIONS})

        return {
            "answer": answer,
            "trace": trace,
            "used_chunks": used_chunks,
            "iterations": self.MAX_ITERATIONS
        }

    async def _execute_tool(self, name: str, args: dict):
        """Dispatch tool calls."""
        if name == "retrieve":
            query = args["query"]
            top_k = min(args.get("top_k", 4), 8)
            embedding = self._embedder.embed(query)
            chunks = self._retriever.search(query, embedding, top_k=top_k)
            return chunks

        elif name == "calculate":
            try:
                # Safe eval for math expressions only
                expr = args["expression"]
                allowed = set("0123456789+-*/().^% ")
                if all(c in allowed for c in expr):
                    result = eval(expr, {"__builtins__": {}})
                    return f"Result: {result}"
                return "Error: Invalid expression"
            except Exception as e:
                return f"Calculation error: {e}"

        elif name == "summarize_chunk":
            text = args["text"][:2000]
            focus = args.get("focus", "key points")
            response = await self.client.chat.completions.create(
                model=self.MODEL,
                messages=[{
                    "role": "user",
                    "content": f"Summarize this text focusing on {focus}:\n\n{text}"
                }],
                max_tokens=200,
                temperature=0.1,
            )
            return response.choices[0].message.content

        return f"Unknown tool: {name}"

    def _format_context(self, chunks: list) -> str:
        """Format chunks into readable context string."""
        if not chunks:
            return "No context available."
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source", f"chunk_{i}")
            score = chunk.get("score", 0)
            text = chunk.get("text", "")
            parts.append(f"[{i}] Source: {source} (relevance: {score:.2f})\n{text}")
        return "\n\n---\n\n".join(parts)
