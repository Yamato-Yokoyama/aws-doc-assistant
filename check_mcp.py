import asyncio
import os
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def main() -> None:
    project_root = Path(__file__).resolve().parent
    server_path = (
        project_root
        / ".venv"
        / "bin"
        / "awslabs.aws-documentation-mcp-server"
    )

    parameters = StdioServerParameters(
        command=str(server_path),
        args=[],
        env=os.environ.copy(),
    )

    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                "search_documentation",
                arguments={
                    "search_phrase": "AWS Lambda timeout limit",
                    "limit": 1,
                },
            )
            print(result.model_dump_json(indent=2, by_alias=True))
            
            # result = await session.list_tools()

            # print("接続成功")
            # for tool in result.tools:
            #     print(f"- {tool.name}: {tool.description}")


if __name__ == "__main__":
    asyncio.run(main())