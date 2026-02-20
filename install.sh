#!/bin/bash
# Installation script for MCP SQL Server

echo "=============================================="
echo "MCP SQL Server - Installation"
echo "=============================================="
echo ""

# Check Python version
echo "Checking Python version..."
python3 --version || { echo "Python 3 not found. Please install Python 3.11+"; exit 1; }

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env template..."
    cat > .env << 'EOF'
# PostgreSQL Configuration
POSTGRES_HOST=your-postgres-host
POSTGRES_PORT=5432
POSTGRES_DB=your_database
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password

# OpenAI API Key (required for embeddings + SQL generation)
OPENAI_API_KEY=sk-your-openai-key

# Anthropic API Key (optional, for future use)
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key

# Embedding model
EMBEDDING_MODEL=text-embedding-3-small

# Claude model (used for server instructions)
CLAUDE_MODEL=claude-sonnet-4-20250514

# Optional: Neo4j for knowledge graph
# NEO4J_URI=bolt://localhost:7687
# NEO4J_USER=neo4j
# NEO4J_PASSWORD=your_password

# Logging
LOG_LEVEL=INFO
EOF
    echo ""
    echo "IMPORTANT: Edit .env and add your database credentials + API keys!"
    echo ""
else
    echo ".env file already exists"
fi

echo ""
echo "=============================================="
echo "Installation complete!"
echo "=============================================="
echo ""
echo "Next steps:"
echo "1. Edit .env with your database credentials and API keys"
echo "2. Optionally edit tables.conf to restrict queryable tables"
echo "3. Optionally add seed knowledge to seed_knowledge.json"
echo "4. Configure Claude Desktop or Claude Code (see README.md)"
echo ""
