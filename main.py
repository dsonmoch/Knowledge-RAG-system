import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

os.environ["GOOGLE_API_KEY"] = api_key

from src.graph.workflow import app

if __name__ == "__main__":

    llm = ChatGoogleGenerativeAI(
        model= "gemini-3.5-flash-lite",
        google_api_key=api_key,
    )
    thread_config = {"configurable": {"thread_id": "knowledge_session"}}

    while True:
        try:
            user_input= input("\n User:").strip()
            if not user_input:
                continue
            print(user_input)
            if user_input.lower() in ["quit", "exit"]:
                print("Session Ended")
                break

            result = app.invoke(
                {
                    "query": user_input,
                },
                config=thread_config
            )

            answer = result["final_response"]
            print(f"\nAssistant:\n{answer}")
            
        except Exception as e:
            print(f"Error in main: {e}")
            