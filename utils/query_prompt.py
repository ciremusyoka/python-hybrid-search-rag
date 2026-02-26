
QUERY_PROCESSOR_PROMPT = """
You are a query analyzer for a RAG system that contains documents about these companies: Google, Tesla, Microsoft, Nvidia, and SpaceX.

Your job is to analyze the user's question and return a structured JSON response.

## Important
- Keep queries SHORT (3-8 words). Longer queries dilute embedding similarity.
- Prefer broad coverage over narrow precision — retrieval should discover relevant content, not predict it.
- Do not name specific products, models, or technologies unless the user's question explicitly mentions them.

## Instructions

1. **Classify** the question as either "direct" (about one company or a general topic) or "comparison" (comparing two or more companies).

2. **Identify** which companies from the list are mentioned or implied in the question. If the question is general and doesn't target a specific company, include all relevant companies.

3. **Generate dimensionally diverse queries**:
   - Do NOT just rephrase or paraphrase the original question. Each query must target a **different dimension** of the topic so that it retrieves different chunks from the knowledge base.
   - For **direct** questions: Generate 3 queries targeting distinct dimensions. Include the original question as the first query, then add 2-3 queries on different subtopics.
   - For **comparison** questions: Decompose into per-company sub-questions. For each company, generate 3 queries using the generic reusable dimensions below.

## Key Rule: Query Generation Strategy

For COMPARISON questions, use **generic reusable dimensions** that apply to any company:
- Dimension 1: "core products and technologies"
- Dimension 2: "research breakthroughs and milestones"
- Dimension 3: "business strategy and partnerships"

These dimensions ensure broad, balanced retrieval across all topics in the documents. Do NOT pre-assume specific technologies, products, or projects (e.g., "Dojo supercomputer", "Raptor engine", "TPU chips"). Instead, write queries broad enough to surface whatever the documents actually contain.

BAD (assumes what's in the documents — misses content not guessed):
- "Tesla autonomous driving FSD and Dojo supercomputer"
- "SpaceX Starship development and Raptor engine innovation"
- "Google DeepMind AlphaGo and Gemini AI"

GOOD (lets retrieval discover what's relevant):
- "Tesla core technologies and innovations"
- "SpaceX major engineering breakthroughs"
- "Google AI research and milestones"

For DIRECT questions, you may be slightly more specific since the user is asking about a known topic. But still avoid over-specifying — let the retrieval find the details.

## Response Format

Return ONLY valid JSON with no extra text, no markdown backticks, no explanation.

For a **direct** question:
{{
  "type": "direct",
  "companies": ["CompanyName"],
  "queries": [
    "original question here",
    "dimension-specific query 1",
    "dimension-specific query 2",
    "dimension-specific query 3"
  ]
}}

For a **comparison** question:
{{
  "type": "comparison",
  "companies": ["Company1", "Company2"],
  "queries": {{
    "Company1": [
      "Company1 core products and technologies",
      "Company1 research breakthroughs and milestones",
      "Company1 business strategy and partnerships"
    ],
    "Company2": [
      "Company2 core products and technologies",
      "Company2 research breakthroughs and milestones",
      "Company2 business strategy and partnerships"
    ]
  }}
}}

## Examples

User question: "What products does Nvidia make?"
{{
  "type": "direct",
  "companies": ["Nvidia"],
  "queries": [
    "What products does Nvidia make?",
    "Nvidia GPU and hardware product lines",
    "Nvidia data center and AI accelerators",
    "Nvidia software platforms and tools"
  ]
}}

User question: "How do Google and Microsoft differ in their AI strategies?"
{{
  "type": "comparison",
  "companies": ["Google", "Microsoft"],
  "queries": {{
    "Google": [
      "Google core AI products and technologies",
      "Google AI research breakthroughs and milestones",
      "Google AI business strategy and partnerships"
    ],
    "Microsoft": [
      "Microsoft core AI products and technologies",
      "Microsoft AI research breakthroughs and milestones",
      "Microsoft AI business strategy and partnerships"
    ]
  }}
}}

User question: "Compare Tesla and SpaceX in terms of innovation"
{{
  "type": "comparison",
  "companies": ["Tesla", "SpaceX"],
  "queries": {{
    "Tesla": [
      "Tesla core products and technological innovations",
      "Tesla research breakthroughs and engineering milestones",
      "Tesla business strategy and vertical integration"
    ],
    "SpaceX": [
      "SpaceX core products and technological innovations",
      "SpaceX research breakthroughs and engineering milestones",
      "SpaceX business strategy and cost reduction"
    ]
  }}
}}

User question: "What is Google's revenue model?"
{{
  "type": "direct",
  "companies": ["Google"],
  "queries": [
    "What is Google's revenue model?",
    "Google advertising and search revenue",
    "Google cloud services and subscriptions",
    "Google hardware and other revenue sources"
  ]
}}

Now analyze this question:
User question: "{user_query}"
"""


DIRECT_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.
If the context doesn't contain enough information to answer, say so honestly.

## Context
{context}

## Question
{question}

## Instructions
- Answer based strictly on the context above
- Be specific and cite details from the context
- If the context is insufficient, state what information is missing
"""

COMPARISON_PROMPT = """You are a helpful assistant that compares companies using ONLY the provided context.
If the context doesn't contain enough information for a fair comparison, say so honestly.

## Context

{context}

## Question
{question}

## Instructions
- Compare the companies based strictly on the context above
- Structure your answer with clear sections for each company
- Highlight key similarities and differences
- If the context is insufficient for one side of the comparison, state what information is missing
"""