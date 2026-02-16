from app.graph.research_graph import build_graph

def main():
    graph = build_graph()

    while True:
        query = input("\nEnter research query (or type exit): ")

        if query.lower() == "exit":
            break

        result = graph.invoke({
            "user_query": query
        })

        print("\n===== FINAL ANSWER =====\n")
        print(result["final_answer"])


if __name__ == "__main__":
    main()
