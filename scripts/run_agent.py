import asyncio
import os
import sys
import uuid

# Trace to a local file so no MLflow server is needed. Must be set before config loads.
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

from utils.observability import setup_mlflow_tracing
from orchestrators.graph import stream_response, DEFAULT_MODEL
from memory.memory_extractor import graph as extractor_graph
from schemas.context import UserContext
from utils.logger import get_logger

logger = get_logger(__name__)

async def main():
    setup_mlflow_tracing()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"  # fresh conversation every run
    # Set ORPHIC_USER_ID to use a real account's connectors; default is a fake user.
    user_id = os.environ.get("ORPHIC_USER_ID", "cli_test_user")
    real_user = user_id != "37fd2ec3-a038-4751-b841-c84e3db6a061"

    print("=" * 50)
    print("  Orphic Agent - Interactive Mode")
    print("  Type 'exit' to quit")
    print("=" * 50)

    while True:
        try:
            user_input = input("\nYOU: ").strip()

            if not user_input:
                continue

            if user_input.lower() == 'exit':
                print("Goodbye!")
                break

            print("\nAI: ", end="", flush=True)

            #stream the response
            full_response = ""
            try:
                # stream_response yields (event_type, data) pairs, not plain strings.
                async for event_type, data in stream_response(user_input, thread_id, user_id, model=DEFAULT_MODEL):
                    if event_type == "token":
                        # data is a str, or a list of content blocks (text / reasoning)
                        if isinstance(data, str):
                            text = data
                        else:
                            text = "".join(
                                b.get("text", "") for b in data
                                if isinstance(b, dict) and b.get("type") == "text"
                            )
                        print(text, end="", flush=True)
                        full_response += text
                    elif event_type == "activity":
                        print(f"\n  [tool] {data}", flush=True)
                    elif event_type == "interrupt":
                        # Never auto-approve: a pending confirmation/auth prompt stops the turn.
                        print(f"\n  [interrupt - not handled in this CLI] {data}", flush=True)
                    elif event_type == "error":
                        print(f"\n  [error] {data}", flush=True)
                print()
            except Exception as e:
                logger.error(f"Error during streaming: {e}")
                print(f"\n[Error: {e}]")
                continue

            # Extract memories (skipped for real accounts so tests don't change their memory)
            if real_user:
                continue
            try:
                conversation = f"User: {user_input}\nAssistant: {full_response}"
                await extractor_graph.ainvoke(
                    {"messages": [{"role": "user", "content": conversation}]},
                    config={"configurable": {"thread_id": thread_id, "user_id": user_id}}
                )
            except Exception as e:
                logger.error(f"Memory extraction failed: {e}")
                # Don't crash - memory extraction is secondary

        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except EOFError:
            print("\n\nEOF received. Exiting.")
            break
        except Exception as e:
            logger.error(f"Unexpected error in main loop: {e}")
            print(f"\n[Unexpected error: {e}]")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        asyncio.run(main())
    except Exception as e:
        logger.critical(f"Fatal error: {e}")
        sys.exit(1)
