#!/usr/bin/env python3
"""
MCP SQL Server — Natural language to SQL with learning memory
"""
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Optional
import re

import asyncpg
import httpx
from anthropic import Anthropic
from openai import OpenAI
from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

try:
    from pgvector.asyncpg import register_vector
    from pgvector import Vector
except Exception:  # pragma: no cover
    register_vector = None
    Vector = None

try:
    from graphiti_core import Graphiti
    from graphiti_core.nodes import EpisodeType
    GRAPHITI_AVAILABLE = True
except ImportError:
    GRAPHITI_AVAILABLE = False
    Graphiti = None
    EpisodeType = None

# Load environment
load_dotenv()

# Logging - only to stderr since filesystem may be read-only
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stderr)
    ]
)
logger = logging.getLogger("mcp-sql-server")


class MCPSQLServer:
    """MCP SQL Server with learning memory"""

    def __init__(self):
        # Config
        self.conn_string = (
            f"postgresql://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
            f"@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
        )
        self.anthropic = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.openai = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self.model = os.getenv('CLAUDE_MODEL', 'claude-opus-4-6')

        # RAG configuration
        self.rag_memory_top_k = int(os.getenv("RAG_MEMORY_TOP_K", "30"))

        self.embedding_api_key = os.getenv("OPENAI_API_KEY")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.embedding_dim = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
        }.get(self.embedding_model)
        self.embedding_backfill_limit = int(os.getenv("EMBEDDING_BACKFILL_LIMIT", "200"))
        self.pgvector_enabled = False
        self.vector_columns_enabled = False

        # Graphiti (Neo4j knowledge graph)
        self.neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD", "compass2025")
        self.graphiti: Optional[Any] = None
        self.graphiti_available = False
        self.graphiti_group_id = os.getenv("GRAPHITI_GROUP_ID", "compass")

        # Table allowlist
        self.allowed_tables: set[str] = self._load_allowed_tables()

        # Table name cache
        self._table_names_cache: list[str] = []
        self._table_names_cache_time: float = 0.0
        self._table_names_cache_ttl: float = 300.0  # 5 minutes

        # Discovery cache
        self._discovery_cache: dict[str, tuple[float, dict]] = {}
        self._discovery_cache_ttl: float = 300.0  # 5 minutes

        # MCP Server
        self.server = Server(
            "mcp-sql-server",
            instructions=os.getenv("MCP_INSTRUCTIONS", """MCP SQL Server - Natural Language Database Assistant

Use this tool when users ask questions about data in the database.

The query_database tool converts natural language to SQL and returns results.
The teach_term tool lets you teach new business term mappings.
The search_context tool looks up what business terms mean.

Always use query_database for data questions.""")
        )
        self.pool: Optional[asyncpg.Pool] = None
        self.setup_handlers()

    async def initialize(self):
        """Initialize database"""
        logger.info("Initializing MCP SQL Server...")

        try:
            self.pool = await asyncpg.create_pool(
                self.conn_string,
                min_size=2,
                max_size=10,
                command_timeout=60,
                ssl='require'
            )

            await self._initialize_tables()
            self._assert_embeddings_configured()
            await self.backfill_query_memory_embeddings(self.embedding_backfill_limit)
            await self._initialize_knowledge_graph()

            logger.info("Server initialized successfully")
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            raise

    def _assert_embeddings_configured(self) -> None:
        if not self.embedding_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required (embeddings are mandatory for memory/schema RAG)."
            )
        if self.embedding_dim is None:
            raise RuntimeError(
                f"Unsupported EMBEDDING_MODEL '{self.embedding_model}'. "
                "Use 'text-embedding-3-small' or 'text-embedding-3-large'."
            )

    async def _initialize_tables(self):
        """Create query memory table"""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS mcp_query_memory (
                    id SERIAL PRIMARY KEY,
                    question TEXT NOT NULL,
                    sql_query TEXT,
                    tables_accessed TEXT[],
                    success BOOLEAN,
                    error_message TEXT,
                    execution_time_ms INTEGER,
                    result_count INTEGER,
                    timestamp TIMESTAMP DEFAULT NOW(),
                    user_feedback JSONB
                )
            """)

            await conn.execute("ALTER TABLE mcp_query_memory ADD COLUMN IF NOT EXISTS doc_text TEXT")
            await conn.execute("ALTER TABLE mcp_query_memory ADD COLUMN IF NOT EXISTS doc_embedding REAL[]")

            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_memory_success
                ON mcp_query_memory(success, timestamp DESC)
            """)

            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_memory_doc_fts
                ON mcp_query_memory
                USING GIN (to_tsvector('english', COALESCE(doc_text, '')))
            """)

            # Optional pgvector support
            self.pgvector_enabled = False
            if self.embedding_dim is not None:
                self.pgvector_enabled = await self._try_enable_pgvector(conn)
            self.vector_columns_enabled = False
            if self.pgvector_enabled:
                await conn.execute(
                    f"ALTER TABLE mcp_query_memory ADD COLUMN IF NOT EXISTS doc_embedding_vec vector({self.embedding_dim})"
                )
                self.vector_columns_enabled = True
                await self._create_vector_indexes(conn)

        logger.info("Memory tables ready")

    async def _try_enable_pgvector(self, conn: asyncpg.Connection) -> bool:
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            return True
        except Exception as e:
            logger.info(f"pgvector not available (vector search disabled; embeddings still stored): {e}")
            return False

    async def _create_vector_indexes(self, conn: asyncpg.Connection) -> None:
        try:
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_memory_doc_embedding_hnsw
                ON mcp_query_memory
                USING hnsw (doc_embedding_vec vector_cosine_ops)
            """)
        except Exception:
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_memory_doc_embedding_ivfflat
                ON mcp_query_memory
                USING ivfflat (doc_embedding_vec vector_cosine_ops) WITH (lists = 100)
            """)

    async def _maybe_register_vector(self, conn: asyncpg.Connection) -> None:
        if not (self.pgvector_enabled and self.vector_columns_enabled and register_vector is not None):
            return
        if getattr(conn, "_mcp_vector_registered", False):
            return
        try:
            await register_vector(conn)
            setattr(conn, "_mcp_vector_registered", True)
        except Exception:
            self.vector_columns_enabled = False

    async def _get_embedding(self, text: str) -> list[float]:
        text = (text or "").strip()
        if not text:
            raise ValueError("Cannot embed empty text")
        text = text[:12000]

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.openai.com/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {self.embedding_api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self.embedding_model, "input": text},
            )
            resp.raise_for_status()
            data = resp.json()
            emb = data["data"][0]["embedding"]
            if self.embedding_dim and len(emb) != self.embedding_dim:
                raise RuntimeError(
                    f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(emb)}"
                )
            return emb

    async def _openai_chat(self, messages: list[dict], system: str = None, model: str = "gpt-5-nano", max_tokens: int = 4096) -> str:
        """Call OpenAI chat completions API (async wrapper around sync client)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._openai_chat_sync(messages, system, model, max_tokens)
        )

    def _openai_chat_sync(self, messages: list[dict], system: str = None, model: str = "gpt-5-nano", max_tokens: int = 4096) -> str:
        """Call OpenAI chat completions API using OpenAI library."""
        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        response = self.openai.chat.completions.create(
            model=model,
            messages=full_messages,
            max_completion_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def _load_allowed_tables(self) -> set[str]:
        """Load table allowlist from tables.conf. Empty set = allow all."""
        conf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.conf")
        if not os.path.exists(conf_path):
            logger.info("No tables.conf found — all tables allowed")
            return set()
        tables = set()
        with open(conf_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    tables.add(line.lower())
        if not tables:
            logger.info("tables.conf is empty — all tables allowed")
            return set()
        logger.info(f"Loaded {len(tables)} allowed tables from tables.conf")
        return tables

    # ── Knowledge Graph (Graphiti / Neo4j) ──────────────────────────

    async def _initialize_knowledge_graph(self):
        """Connect to Neo4j via Graphiti and seed domain knowledge."""
        if not GRAPHITI_AVAILABLE:
            logger.warning("graphiti-core not installed — knowledge graph disabled")
            return

        try:
            self.graphiti = Graphiti(self.neo4j_uri, self.neo4j_user, self.neo4j_password)
            await self.graphiti.build_indices_and_constraints()
            self.graphiti_available = True
            logger.info("Connected to Neo4j via Graphiti")
        except Exception as e:
            logger.warning(f"Graphiti init failed (knowledge graph disabled): {e}")
            self.graphiti = None
            self.graphiti_available = False
            return

        await self._seed_knowledge_graph()
        logger.info("Knowledge graph ready")

    async def _seed_knowledge_graph(self):
        """Seed domain knowledge into Graphiti (idempotent via search check)."""
        if not self.graphiti_available:
            return

        # Load seed episodes from seed_knowledge.json if it exists
        seed_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_knowledge.json")
        if os.path.exists(seed_path):
            try:
                with open(seed_path) as f:
                    episodes = json.load(f)
                if not isinstance(episodes, list):
                    logger.warning("seed_knowledge.json must be a JSON array of [name, body] pairs")
                    episodes = []
            except Exception as e:
                logger.warning(f"Failed to load seed_knowledge.json: {e}")
                episodes = []
        else:
            episodes = []

        if not episodes:
            return

        # Quick check: if we already get results for the first seed term, skip seeding
        try:
            test = await self.graphiti.search(episodes[0][0], group_ids=[self.graphiti_group_id], num_results=1)
            if test:
                logger.info("Knowledge graph already seeded")
                return
        except Exception:
            pass

        seeded = 0
        for name, body in episodes:
            try:
                await self.graphiti.add_episode(
                    name=f"seed_{name}",
                    episode_body=body,
                    source=EpisodeType.text,
                    source_description="system_seed",
                    reference_time=datetime.now(timezone.utc),
                    group_id=self.graphiti_group_id,
                )
                seeded += 1
            except Exception as e:
                logger.warning(f"Failed to seed {name}: {e}")
        if seeded:
            logger.info(f"Seeded {seeded} knowledge episodes into Graphiti")

    async def _search_knowledge(self, question: str, num_results: int = 15) -> list[str]:
        """Search Graphiti knowledge graph. Returns fact strings."""
        question = (question or "").strip()
        if not question or not self.graphiti_available:
            return []
        try:
            edges = await self.graphiti.search(
                question, group_ids=[self.graphiti_group_id], num_results=num_results,
            )
            return [edge.fact for edge in edges if edge.fact]
        except Exception as e:
            logger.warning(f"Graphiti search failed: {e}")
            return []

    async def _record_episode(self, name: str, body: str, source: str = "query"):
        """Record a knowledge episode in Graphiti (fire-and-forget safe)."""
        if not self.graphiti_available:
            return
        try:
            await self.graphiti.add_episode(
                name=name,
                episode_body=body,
                source=EpisodeType.text,
                source_description=source,
                reference_time=datetime.now(timezone.utc),
                group_id=self.graphiti_group_id,
            )
        except Exception as e:
            logger.warning(f"Failed to record episode: {e}")

    # ── Table Discovery ─────────────────────────────────────────────

    async def _get_all_table_names(self) -> list[str]:
        """Get all table names (cached, 5min TTL), filtered by allowlist."""
        now = time.time()
        if self._table_names_cache and (now - self._table_names_cache_time) < self._table_names_cache_ttl:
            return self._table_names_cache

        tables = await self._list_all_tables()
        self._table_names_cache = tables
        self._table_names_cache_time = now
        return tables

    async def _list_all_tables(self) -> list[str]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """)
            tables = [r["table_name"] for r in rows]
            if self.allowed_tables:
                tables = [t for t in tables if t.lower() in self.allowed_tables]
            return tables

    async def _discover_table(self, table_name: str) -> dict:
        """Discover a table: columns, FKs, samples, distinct values via pg_stats.
        All queries run in parallel. Results cached 5 minutes."""
        if self.allowed_tables and table_name.lower() not in self.allowed_tables:
            return {"table_name": table_name, "error": "not in allowlist"}

        now = time.time()
        if table_name in self._discovery_cache:
            cached_time, cached_result = self._discovery_cache[table_name]
            if (now - cached_time) < self._discovery_cache_ttl:
                return cached_result

        async with self.pool.acquire() as conn:
            # All structural queries in parallel
            col_task = conn.fetch("""
                SELECT column_name, udt_name AS data_type, is_nullable, ordinal_position
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = $1
                ORDER BY ordinal_position
            """, table_name)

            rowcount_task = conn.fetchval(
                "SELECT reltuples::bigint FROM pg_class WHERE relname = $1", table_name
            )

            fk_task = conn.fetch("""
                SELECT kcu.column_name,
                       ccu.table_name AS foreign_table,
                       ccu.column_name AS foreign_column
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu ON tc.constraint_name = kcu.constraint_name
                JOIN information_schema.constraint_column_usage ccu ON tc.constraint_name = ccu.constraint_name
                WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_name = $1
            """, table_name)

            sample_task = conn.fetch(f'SELECT * FROM "{table_name}" LIMIT 5')

            pgstats_task = conn.fetch("""
                SELECT attname, null_frac, n_distinct,
                       most_common_vals::text AS mcv, most_common_freqs::text AS mcf
                FROM pg_stats
                WHERE schemaname = 'public' AND tablename = $1
            """, table_name)

            col_rows, row_count, fk_rows, sample_rows_raw, pgstats_rows = await asyncio.gather(
                col_task, rowcount_task, fk_task, sample_task, pgstats_task,
                return_exceptions=True
            )

            if isinstance(col_rows, Exception) or not col_rows:
                return {"table_name": table_name, "error": "table not found"}
            if isinstance(row_count, Exception):
                row_count = None
            if isinstance(fk_rows, Exception):
                fk_rows = []
            if isinstance(sample_rows_raw, Exception):
                sample_rows_raw = []
            if isinstance(pgstats_rows, Exception):
                pgstats_rows = []

            if row_count is not None:
                row_count = max(0, int(row_count))

            columns = [{"name": r["column_name"], "type": r["data_type"],
                         "nullable": r["is_nullable"] == "YES"} for r in col_rows]

            sample_rows = []
            for r in sample_rows_raw:
                sample_rows.append({k: str(v)[:100] for k, v in dict(r).items() if v is not None})

            fks = [{"column": r["column_name"], "references": f"{r['foreign_table']}.{r['foreign_column']}"}
                   for r in fk_rows]

            # Build pg_stats lookup
            col_stats = {}
            for r in pgstats_rows:
                col_stats[r["attname"]] = {
                    "null_frac": float(r["null_frac"]) if r["null_frac"] else 0.0,
                    "n_distinct": float(r["n_distinct"]) if r["n_distinct"] else 0,
                    "mcv": r["mcv"], "mcf": r["mcf"],
                }

            # Extract distinct values from pg_stats (instant, no table scan)
            distinct_values = {}
            text_types = {"text", "varchar", "bpchar", "name", "citext", "bool"}
            for col in columns:
                if col["type"] not in text_types:
                    continue
                stats = col_stats.get(col["name"])
                if not stats or not stats["mcv"]:
                    continue
                nd = stats["n_distinct"]
                if nd and (0 < nd <= 50 or (nd < 0 and abs(nd) * (row_count or 0) <= 50)):
                    try:
                        vals = self._parse_pg_array(stats["mcv"])
                        freqs = [float(f) for f in self._parse_pg_array(stats["mcf"])] if stats["mcf"] else []
                        if vals:
                            entries = []
                            total = row_count or 1
                            for i, v in enumerate(vals[:30]):
                                cnt = int(freqs[i] * total) if i < len(freqs) else 0
                                entries.append(f'"{v}" ({cnt})')
                            distinct_values[col["name"]] = entries
                    except Exception:
                        pass

            # NULL rates from pg_stats
            null_rates = {}
            if row_count and row_count > 0:
                for col in columns:
                    stats = col_stats.get(col["name"])
                    if stats and stats["null_frac"] > 0.01:
                        pct = round(100 * stats["null_frac"], 1)
                        null_rates[col["name"]] = f"{pct}% NULL"

            # ID column samples (parallel)
            id_cols = [c for c in columns if c["name"].endswith("_id") or c["name"] == "id"]
            id_columns = {}
            if id_cols:
                async def _sample_id(col_name, col_type):
                    try:
                        rows = await conn.fetch(f"""
                            SELECT DISTINCT "{col_name}"::text AS val
                            FROM "{table_name}" WHERE "{col_name}" IS NOT NULL LIMIT 5
                        """)
                        return col_name, {"type": col_type, "samples": [r["val"] for r in rows]}
                    except Exception:
                        return col_name, {"type": col_type, "samples": []}

                id_results = await asyncio.gather(
                    *[_sample_id(c["name"], c["type"]) for c in id_cols],
                    return_exceptions=True
                )
                for res in id_results:
                    if not isinstance(res, Exception):
                        id_columns[res[0]] = res[1]

            result = {
                "table_name": table_name, "row_count": row_count,
                "columns": columns, "sample_rows": sample_rows,
                "foreign_keys": fks, "distinct_values": distinct_values,
                "null_rates": null_rates, "id_columns": id_columns,
            }
            self._discovery_cache[table_name] = (now, result)
            return result

    @staticmethod
    def _parse_pg_array(s: str) -> list[str]:
        """Parse a Postgres array literal like {val1,val2,val3}."""
        if not s:
            return []
        s = s.strip()
        if s.startswith("{") and s.endswith("}"):
            s = s[1:-1]
        if not s:
            return []
        result = []
        current = ""
        in_quotes = False
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == '"' and not in_quotes:
                in_quotes = True
            elif ch == '"' and in_quotes:
                if i + 1 < len(s) and s[i + 1] == '"':
                    current += '"'
                    i += 1
                else:
                    in_quotes = False
            elif ch == ',' and not in_quotes:
                result.append(current)
                current = ""
            else:
                current += ch
            i += 1
        result.append(current)
        return result

    def _guess_tables(self, question: str, knowledge_facts: list[str],
                      memory: dict, all_tables: list[str]) -> list[str]:
        """Fast heuristic table selection from knowledge + memory + keywords."""
        all_tables_set = set(all_tables)
        all_tables_lower = {t.lower(): t for t in all_tables}
        guessed = set()

        # From question keywords (highest priority — user explicitly named these)
        q_lower = question.lower()
        for t in all_tables:
            tl = t.lower()
            bare = tl.removeprefix("bh_")
            if bare and (bare in q_lower or tl in q_lower):
                guessed.add(t)

        # From top 3 memory results only (highest similarity)
        top_memory = sorted(
            memory.get("similar_queries", []),
            key=lambda sq: sq.get("score", 0), reverse=True
        )[:3]
        for sq in top_memory:
            for t in (sq.get("tables_accessed") or []):
                if t in all_tables_set:
                    guessed.add(t)

        # From knowledge facts (only if table name appears as a whole word)
        for fact in knowledge_facts:
            fact_lower = fact.lower()
            for tl, t in all_tables_lower.items():
                if tl in fact_lower:
                    guessed.add(t)

        # Default fallback tables (configurable via env)
        if not guessed:
            default_tables_str = os.getenv("DEFAULT_TABLES", "")
            if default_tables_str:
                defaults = {t.strip() for t in default_tables_str.split(",") if t.strip()}
            else:
                defaults = set()
            guessed = defaults & all_tables_set
            if not guessed:
                # If no defaults configured, use first 5 tables alphabetically
                guessed = set(all_tables[:5])

        return list(guessed)[:6]

    # ── MCP Tool Handlers ───────────────────────────────────────────

    def setup_handlers(self):
        """Setup MCP tools"""

        @self.server.list_tools()
        async def list_tools() -> list[Tool]:
            return [
                Tool(
                    name="query_database",
                    description="Ask questions about the database in natural language. Returns SQL and results.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "Your question in natural language"}
                        },
                        "required": ["question"]
                    }
                ),
                Tool(
                    name="teach_term",
                    description="Teach the system a business term mapping (e.g., 'contractor' means 'candidate' table)",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "business_term": {"type": "string", "description": "The business term users might say"},
                            "database_term": {"type": "string", "description": "The actual database table/column name"},
                            "table_name": {"type": "string", "description": "The table this term relates to"},
                            "context": {"type": "string", "description": "Additional context about this mapping"}
                        },
                        "required": ["business_term", "database_term"]
                    }
                ),
                Tool(
                    name="correct_query",
                    description="Record a correction for a previous query result. The correction is stored as domain knowledge and used to improve future queries.",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query_id": {"type": "integer", "description": "The query_id from a previous query_database result"},
                            "correction": {"type": "string", "description": "What was wrong and what the correct answer should be"}
                        },
                        "required": ["query_id", "correction"]
                    }
                ),
                Tool(
                    name="search_context",
                    description=(
                        "Look up what business terms mean in this database. "
                        "Use this when you need to understand what a word or phrase means, "
                        "or find the right table/column for a concept. "
                        "Pass multiple terms to look up several at once."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Business terms or phrases to look up (e.g. ['unowned', 'active candidate', 'placement fee'])"
                            }
                        },
                        "required": ["terms"]
                    }
                ),
            ]

        @self.server.call_tool()
        async def call_tool(name: str, arguments: Any) -> list[TextContent]:
            try:
                if name == "query_database":
                    result = await self.query_database(
                        arguments["question"],
                        arguments.get("max_retries", 3)
                    )
                elif name == "teach_term":
                    result = await self.teach_term(**arguments)
                elif name == "correct_query":
                    result = await self.correct_query(
                        query_id=arguments["query_id"],
                        correction=arguments["correction"]
                    )
                elif name == "search_context":
                    result = await self.search_context(arguments["terms"])
                else:
                    result = {"error": f"Unknown tool: {name}"}

                return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]

            except Exception as e:
                logger.error(f"Tool error: {e}", exc_info=True)
                return [TextContent(type="text", text=json.dumps({"error": str(e)}))]

    # ── query_database ──────────────────────────────────────────────

    async def query_database(self, question: str, max_retries: int = 3) -> dict:
        """Pipeline: context -> heuristic tables -> parallel discovery -> SQL -> execute."""
        start_time = datetime.now()
        t0 = time.time()
        logger.info(f"Question: {question}")

        # Step 1: Parallel — knowledge + memory + table list
        knowledge_facts, memory, all_tables = await asyncio.gather(
            self._search_knowledge(question),
            self.search_memory(question, 10),
            self._get_all_table_names(),
        )
        logger.info(f"Context: {time.time()-t0:.1f}s")

        # Step 2: Heuristic table selection (instant, no LLM)
        candidate_tables = self._guess_tables(question, knowledge_facts, memory, all_tables)
        logger.info(f"Tables: {candidate_tables}")

        # Step 3: Discover all candidate tables in parallel
        t1 = time.time()
        all_tables_set = set(all_tables)
        discovered: dict[str, dict] = {}
        if candidate_tables:
            results = await asyncio.gather(
                *[self._discover_table(t) for t in candidate_tables],
                return_exceptions=True,
            )
            for d in results:
                if isinstance(d, dict) and "error" not in d:
                    discovered[d["table_name"]] = d
        query_results = None
        logger.info(f"Discovery: {time.time()-t1:.1f}s ({list(discovered.keys())})")

        # Step 4: Generate SQL + execute with retry
        attempt = 0
        last_error = None

        while attempt < max_retries:
            try:
                t2 = time.time()
                sql_query = await self._generate_sql(
                    question, list(discovered.values()), knowledge_facts,
                    memory, last_error, query_results,
                )
                sql_query = self._sanitize_sql(sql_query)
                logger.info(f"SQL gen: {time.time()-t2:.1f}s")
                logger.info(f"Attempt {attempt + 1} SQL: {sql_query[:200]}...")

                async with self.pool.acquire() as conn:
                    await self._validate_sql(sql_query)
                    await conn.execute(f"EXPLAIN {sql_query}")
                    results = await conn.fetch(sql_query)

                exec_time = int((datetime.now() - start_time).total_seconds() * 1000)
                tables = self._extract_tables(sql_query)

                query_id = await self._log_query(
                    question, sql_query, tables, True, None, exec_time, len(results)
                )

                asyncio.create_task(self._record_episode(
                    name=f"query_{query_id}",
                    body=f"Question: {question}\nSQL: {sql_query}\nTables: {', '.join(tables)}\nRows: {len(results)}",
                    source="query",
                ))

                logger.info(f"Query {query_id}: {len(results)} rows in {exec_time}ms")
                return {
                    "success": True, "query_id": query_id, "sql": sql_query,
                    "results": [dict(r) for r in results],
                    "row_count": len(results), "execution_time_ms": exec_time,
                    "attempt": attempt + 1,
                }

            except Exception as e:
                last_error = str(e)
                attempt += 1
                logger.warning(f"Attempt {attempt} failed: {e}")

                if attempt >= max_retries:
                    await self._log_query(question, None, [], False, last_error)
                    return {"success": False, "error": last_error, "attempts": attempt}

                # Discover tables mentioned in error that we missed
                error_tables = self._extract_tables(last_error)
                new_tables = [t for t in error_tables if t not in discovered and t in all_tables_set]
                if new_tables:
                    logger.info(f"Retry: discovering {new_tables}")
                    retry_results = await asyncio.gather(
                        *[self._discover_table(t) for t in new_tables],
                        return_exceptions=True,
                    )
                    for d in retry_results:
                        if isinstance(d, dict) and "error" not in d:
                            discovered[d["table_name"]] = d

                await asyncio.sleep(0.3)

    async def _generate_sql(self, question, discoveries, knowledge_facts, memory,
                            last_error, query_results=None):
        """Generate SQL from question + all gathered context."""
        prompt_parts = [f"# Task\nConvert to SQL: **{question}**\n"]

        if knowledge_facts:
            prompt_parts.append("# DOMAIN KNOWLEDGE (HIGHEST PRIORITY)")
            prompt_parts.append("These facts define what words MEAN. Always use them.")
            for fact in knowledge_facts:
                prompt_parts.append(f"- {fact}")
            prompt_parts.append("")

        if memory.get("similar_queries"):
            top_queries = sorted(
                memory["similar_queries"],
                key=lambda sq: sq.get("score", 0), reverse=True
            )[:5]
            prompt_parts.append("# QUERY MEMORY — Proven SQL Patterns")
            for sq in top_queries:
                prompt_parts.append(f"Q: {sq['question']}\nSQL: {sq['sql_query']}")
            prompt_parts.append("")

        if discoveries:
            prompt_parts.append("# DATABASE SCHEMA (Live Discovery)")
            prompt_parts.append(
                "**Data is DIRTY and UNCLEANED.**\n"
                "- ONLY use column names listed below.\n"
                "- For filters: ONLY use values from 'Actual Values'. Do NOT invent values.\n"
                "- For JOINs: check ID column types match. Cast if needed (e.g., col::text).\n"
                "- Use TRIM() and ILIKE for text matching — data has trailing spaces.\n"
                "- Check NULL rates before assuming a column has data.\n"
            )
            for disc in discoveries:
                prompt_parts.append(f"\n## {disc['table_name']}")
                rc = disc.get("row_count")
                if rc is not None:
                    prompt_parts.append(f"~{rc:,} rows")

                cols = disc.get("columns", [])
                if cols:
                    prompt_parts.append("Columns:")
                    for c in cols[:200]:
                        prompt_parts.append(f"  - {c['name']} ({c['type']}, {'nullable' if c['nullable'] else 'NOT NULL'})")

                fks = disc.get("foreign_keys", [])
                if fks:
                    prompt_parts.append("Foreign Keys:")
                    for fk in fks:
                        prompt_parts.append(f"  - {fk['column']} -> {fk['references']}")

                id_cols = disc.get("id_columns", {})
                if id_cols:
                    prompt_parts.append("ID Columns (check types for JOINs):")
                    for col_name, info in id_cols.items():
                        samples = ", ".join(info.get("samples", [])[:5])
                        prompt_parts.append(f"  - {col_name} (type={info['type']}, samples: {samples})")

                dv = disc.get("distinct_values", {})
                if dv:
                    prompt_parts.append("Actual Values (ONLY use these for filters):")
                    for col_name, values in dv.items():
                        prompt_parts.append(f"  {col_name}: {', '.join(values[:25])}")

                nr = disc.get("null_rates", {})
                if nr:
                    prompt_parts.append("NULL Rates:")
                    for col_name, rate in list(nr.items())[:15]:
                        prompt_parts.append(f"  {col_name}: {rate}")

                samples = disc.get("sample_rows", [])
                if samples:
                    prompt_parts.append("Sample Rows:")
                    for i, s in enumerate(samples[:3]):
                        prompt_parts.append(f"  Row {i+1}: {s}")
            prompt_parts.append("")

        if query_results:
            prompt_parts.append("# EXPLORATORY QUERY RESULTS")
            for qr in query_results:
                prompt_parts.append(f"Query: {qr['sql']}")
                for i, row in enumerate(qr.get("results", [])[:10]):
                    prompt_parts.append(f"  Row {i+1}: {row}")
            prompt_parts.append("")

        if last_error:
            prompt_parts.append(f"# Previous Error\n{last_error}\nFix this error. Check column names and types.\n")

        prompt_parts.append(
            "# Constraints\n"
            "- Single PostgreSQL SELECT statement.\n"
            "- No DDL/DML. No comments. No markdown.\n"
            "- For text filters: use TRIM() and ILIKE. Data has trailing spaces.\n"
            "- If an Actual Value is shown in quotes, match it exactly.\n"
            "- Verify ID column types match for JOINs.\n"
            "\n# Response\nReturn ONLY the SQL query:"
        )
        prompt = "\n".join(prompt_parts)

        sql = await self._openai_chat(
            messages=[{"role": "user", "content": prompt}],
            system=(
                "You are a PostgreSQL expert for a database with DIRTY, UNCLEANED data. "
                "Generate ONLY valid SQL. Use Domain Knowledge for term definitions. "
                "Use Schema Discovery for exact column names and filter values. "
                "Use Query Memory for proven patterns. Never guess values."
            ),
            max_tokens=2000,
        )
        sql = sql.strip().replace("```sql", "").replace("```", "").strip()
        return sql

    def _sanitize_sql(self, sql: str) -> str:
        sql = (sql or "").strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()
        if sql.endswith(";"):
            sql = sql[:-1].rstrip()
        return sql

    async def _validate_sql(self, sql: str) -> None:
        sql = (sql or "").strip()
        if not sql:
            raise ValueError("Empty SQL generated")
        if ";" in sql:
            raise ValueError("Multiple statements are not allowed")
        head = sql.lstrip().lower()
        if not (head.startswith("select") or head.startswith("with")):
            raise ValueError("Only SELECT queries are allowed")
        forbidden = [
            "insert", "update", "delete", "merge", "drop", "alter",
            "create", "truncate", "grant", "revoke", "comment", "copy",
            "vacuum", "analyze",
        ]
        lowered = re.sub(r"\\s+", " ", head)
        for kw in forbidden:
            if re.search(rf"\\b{re.escape(kw)}\\b", lowered):
                raise ValueError(f"Disallowed keyword in SQL: {kw}")

    # ── teach_term ──────────────────────────────────────────────────

    async def teach_term(self, business_term: str, database_term: str,
                         table_name: str = None, context: str = None) -> dict:
        """Teach a domain term via Graphiti."""
        if not self.graphiti_available:
            return {"error": "Knowledge graph not available (Neo4j/Graphiti not connected)"}

        parts = [f'"{business_term}" means {database_term}']
        if table_name:
            parts.append(f"in table {table_name}")
        if context:
            parts.append(context)
        body = ". ".join(parts)

        await self._record_episode(name=f"teach_{business_term}", body=body, source="teach")

        logger.info(f"Learned: '{business_term}' -> '{database_term}'")
        return {"success": True, "message": f"Learned: '{business_term}' means '{database_term}'"}

    # ── correct_query ───────────────────────────────────────────────

    async def correct_query(self, query_id: int, correction: str) -> dict:
        """Record a correction via Graphiti."""
        if not self.graphiti_available:
            return {"error": "Knowledge graph not available (Neo4j/Graphiti not connected)"}

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT question, sql_query FROM mcp_query_memory WHERE id = $1",
                query_id
            )
        if not row:
            return {"error": f"Query ID {query_id} not found"}

        body = (
            f"CORRECTION for question: {row['question']}\n"
            f"Original SQL: {row['sql_query']}\n"
            f"Correction: {correction}"
        )

        await self._record_episode(name=f"correction_{query_id}", body=body, source="correction")

        logger.info(f"Recorded correction for query {query_id}")
        return {"success": True, "message": f"Correction recorded for query {query_id}"}

    # ── search_context ──────────────────────────────────────────────

    async def search_context(self, terms: list[str]) -> dict:
        """Look up business terms in the knowledge graph and query memory."""
        results = {}
        for term in terms:
            term = (term or "").strip()
            if not term:
                continue

            context = {"term": term, "knowledge_facts": [], "related_queries": []}

            # Search knowledge graph
            facts = await self._search_knowledge(term, num_results=5)
            context["knowledge_facts"] = facts

            # Search query memory for related queries
            memory = await self.search_memory(term, limit=3)
            for sq in memory.get("similar_queries", []):
                context["related_queries"].append({
                    "question": sq.get("question"),
                    "sql": sq.get("sql_query"),
                    "tables": sq.get("tables_accessed"),
                })

            results[term] = context

        return results

    # ── Memory & Utility ────────────────────────────────────────────

    async def search_memory(self, question: str, limit: int = 30) -> dict:
        """Find similar past queries (embeddings are mandatory)."""
        question = (question or "").strip()
        async with self.pool.acquire() as conn:
            await self._maybe_register_vector(conn)

            if not question:
                results = await conn.fetch("""
                    SELECT id, question, sql_query, tables_accessed,
                           result_count, execution_time_ms, timestamp,
                           0.0::float AS score
                    FROM mcp_query_memory
                    WHERE success = true
                    ORDER BY timestamp DESC
                    LIMIT $1
                """, limit)
                return {"similar_queries": [dict(r) for r in results]}

            query_embedding = await self._get_embedding(f"Query: {question}")

            if self.vector_columns_enabled and Vector is not None:
                rows = await conn.fetch("""
                    SELECT id, question, sql_query, tables_accessed,
                           result_count, execution_time_ms, timestamp,
                           (1 - (doc_embedding_vec <=> $1))::float AS score
                    FROM mcp_query_memory
                    WHERE success = true
                      AND doc_embedding_vec IS NOT NULL
                    ORDER BY doc_embedding_vec <=> $1
                    LIMIT $2
                """, Vector(query_embedding), limit)
                return {"similar_queries": [dict(r) for r in rows]}

            # Portable path: use stored REAL[] embeddings and score in Python.
            candidate_fts_limit = max(50, min(200, limit * 20))
            candidate_recent_limit = max(100, min(300, limit * 50))

            fts_ids = await conn.fetch("""
                WITH q AS (SELECT websearch_to_tsquery('english', $1) AS query)
                SELECT id
                FROM mcp_query_memory, q
                WHERE success = true
                  AND to_tsvector('english', COALESCE(doc_text, '')) @@ q.query
                ORDER BY ts_rank(to_tsvector('english', COALESCE(doc_text, '')), q.query) DESC, timestamp DESC
                LIMIT $2
            """, question, candidate_fts_limit)
            recent_ids = await conn.fetch("""
                SELECT id
                FROM mcp_query_memory
                WHERE success = true
                ORDER BY timestamp DESC
                LIMIT $1
            """, candidate_recent_limit)

            ids = list({r["id"] for r in fts_ids} | {r["id"] for r in recent_ids})
            if not ids:
                return {"similar_queries": []}

            rows = await conn.fetch("""
                SELECT id, question, sql_query, tables_accessed,
                       result_count, execution_time_ms, timestamp, doc_embedding
                FROM mcp_query_memory
                WHERE id = ANY($1::int[])
                  AND doc_embedding IS NOT NULL
            """, ids)

            scored = []
            for r in rows:
                d = dict(r)
                d["score"] = self._cosine_similarity(query_embedding, d.pop("doc_embedding"))
                scored.append(d)

            scored.sort(key=lambda x: (x.get("score", 0.0), x.get("timestamp")), reverse=True)
            return {"similar_queries": scored[:limit]}

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) != len(b):
            return 0.0
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for x, y in zip(a, b):
            dot += float(x) * float(y)
            norm_a += float(x) * float(x)
            norm_b += float(y) * float(y)
        if norm_a <= 0.0 or norm_b <= 0.0:
            return 0.0
        return dot / ((norm_a**0.5) * (norm_b**0.5))

    async def backfill_query_memory_embeddings(self, limit: int = 200) -> dict:
        """Backfill embeddings for recent query memory rows that are missing them."""
        limit = max(0, int(limit or 0))
        if limit == 0:
            return {"success": True, "backfilled": 0}

        async with self.pool.acquire() as conn:
            await self._maybe_register_vector(conn)
            rows = await conn.fetch("""
                SELECT id, question, sql_query, tables_accessed, error_message
                FROM mcp_query_memory
                WHERE doc_embedding IS NULL
                ORDER BY timestamp DESC
                LIMIT $1
            """, limit)

            backfilled = 0
            for r in rows:
                doc_parts = [f"Question: {r['question']}"]
                if r["sql_query"]:
                    doc_parts.append(f"SQL: {r['sql_query']}")
                if r["tables_accessed"]:
                    doc_parts.append("Tables: " + " ".join(r["tables_accessed"]))
                if r["error_message"]:
                    doc_parts.append(f"Error: {r['error_message']}")
                doc_text = "\n".join(doc_parts)

                emb = await self._get_embedding(doc_text)
                if self.vector_columns_enabled and Vector is not None:
                    await conn.execute("""
                        UPDATE mcp_query_memory
                        SET doc_text = COALESCE(doc_text, $2),
                            doc_embedding = $3,
                            doc_embedding_vec = $4
                        WHERE id = $1
                    """, r["id"], doc_text, emb, Vector(emb))
                else:
                    await conn.execute("""
                        UPDATE mcp_query_memory
                        SET doc_text = COALESCE(doc_text, $2),
                            doc_embedding = $3
                        WHERE id = $1
                    """, r["id"], doc_text, emb)
                backfilled += 1

        if backfilled:
            logger.info(f"Backfilled query embeddings: {backfilled}")
        return {"success": True, "backfilled": backfilled}

    async def _log_query(self, question, sql, tables, success, error,
                        exec_time=None, result_count=None) -> int:
        """Log query to memory with embedding."""
        doc_parts = [f"Question: {question}"]
        if sql:
            doc_parts.append(f"SQL: {sql}")
        if tables:
            doc_parts.append("Tables: " + " ".join(tables))
        if error:
            doc_parts.append(f"Error: {error}")
        doc_text = "\n".join(doc_parts)

        async with self.pool.acquire() as conn:
            await self._maybe_register_vector(conn)

            doc_embedding = await self._get_embedding(doc_text)

            if self.vector_columns_enabled and Vector is not None:
                query_id = await conn.fetchval("""
                    INSERT INTO mcp_query_memory
                    (question, sql_query, tables_accessed, success, error_message,
                     execution_time_ms, result_count, doc_text, doc_embedding, doc_embedding_vec)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    RETURNING id
                """, question, sql, tables, success, error, exec_time, result_count, doc_text, doc_embedding, Vector(doc_embedding))
            else:
                query_id = await conn.fetchval("""
                    INSERT INTO mcp_query_memory
                    (question, sql_query, tables_accessed, success, error_message,
                     execution_time_ms, result_count, doc_text, doc_embedding)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    RETURNING id
                """, question, sql, tables, success, error, exec_time, result_count, doc_text, doc_embedding)

            return query_id

    def _extract_tables(self, sql: str) -> list[str]:
        """Extract table names from SQL."""
        if not sql:
            return []
        pattern = r'\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b'
        matches = re.findall(pattern, sql, re.IGNORECASE)
        return list(set(matches))

    async def get_schema(self, table_name: str = None) -> dict:
        """Get database schema."""
        async with self.pool.acquire() as conn:
            if table_name:
                query = """
                    SELECT table_name, column_name, udt_name as data_type
                    FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = $1
                    ORDER BY ordinal_position
                """
                rows = await conn.fetch(query, table_name)
            else:
                query = """
                    SELECT table_name, column_name, udt_name as data_type
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                    ORDER BY table_name, ordinal_position
                """
                rows = await conn.fetch(query)

            schema = {}
            for row in rows:
                tbl = row['table_name']
                if tbl not in schema:
                    schema[tbl] = {"columns": []}
                schema[tbl]["columns"].append({
                    "name": row['column_name'],
                    "type": row['data_type']
                })

            return {"tables": schema}

    async def provide_feedback(self, query_id: int, feedback: str,
                               correct_answer: str = None) -> dict:
        """Store feedback for a query."""
        feedback_obj = {
            "feedback": feedback,
            "correct_answer": correct_answer,
            "timestamp": datetime.now().isoformat()
        }

        async with self.pool.acquire() as conn:
            await conn.execute("""
                UPDATE mcp_query_memory
                SET user_feedback = $2
                WHERE id = $1
            """, query_id, json.dumps(feedback_obj))

        return {"success": True}

    async def get_stats(self, days: int = 7) -> dict:
        """Get query statistics."""
        async with self.pool.acquire() as conn:
            stats = await conn.fetchrow("""
                SELECT
                    COUNT(*) as total_queries,
                    COUNT(*) FILTER (WHERE success = true) as successful,
                    COUNT(*) FILTER (WHERE success = false) as failed,
                    AVG(execution_time_ms) FILTER (WHERE success = true) as avg_exec_time,
                    COUNT(DISTINCT question) as unique_questions
                FROM mcp_query_memory
                WHERE timestamp > NOW() - INTERVAL '%s days'
            """ % days)

            return dict(stats)

    async def cleanup(self):
        """Cleanup connections."""
        if self.graphiti:
            try:
                await self.graphiti.close()
            except Exception:
                pass
        if self.pool:
            await self.pool.close()


async def main():
    """Entry point"""
    mcp = MCPSQLServer()

    try:
        await mcp.initialize()

        logger.info("Starting MCP SQL Server on stdio...")
        async with stdio_server() as (read_stream, write_stream):
            await mcp.server.run(
                read_stream,
                write_stream,
                mcp.server.create_initialization_options()
            )
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        await mcp.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
