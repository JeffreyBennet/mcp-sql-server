#!/usr/bin/env python3
"""
MCP SQL Server - SSE Transport for Remote/Container Deployment

This is the HTTP/SSE entrypoint for remote access.
Run locally: python server_sse.py
"""
import os
import logging
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.requests import Request
from starlette.responses import Response, JSONResponse
from mcp.server.sse import SseServerTransport

from server import MCPSQLServer, logger


# Global MCP instance (initialized in lifespan)
mcp: MCPSQLServer = None

# SSE transport - messages endpoint for client POST requests
sse = SseServerTransport("/messages/")


async def handle_sse(request: Request) -> Response:
    """Handle SSE connection from MCP client."""
    async with sse.connect_sse(
        request.scope, request.receive, request._send
    ) as streams:
        await mcp.server.run(
            streams[0],
            streams[1],
            mcp.server.create_initialization_options()
        )
    return Response()


async def health_check(request: Request) -> JSONResponse:
    """Health check endpoint."""
    return JSONResponse({
        "status": "healthy",
        "service": "mcp-sql-server"
    })


@asynccontextmanager
async def lifespan(app: Starlette):
    """Initialize MCP server on startup, cleanup on shutdown."""
    global mcp
    mcp = MCPSQLServer()
    await mcp.initialize()
    logger.info("SSE server ready - endpoints: /health, /sse, /messages/")
    yield
    await mcp.cleanup()
    logger.info("SSE server shutdown complete")


# Starlette application
app = Starlette(
    routes=[
        Route("/health", health_check, methods=["GET"]),
        Route("/sse", handle_sse, methods=["GET"]),
        Mount("/messages/", app=sse.handle_post_message),
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))

    logger.info(f"Starting MCP SQL Server SSE on {host}:{port}")
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )
