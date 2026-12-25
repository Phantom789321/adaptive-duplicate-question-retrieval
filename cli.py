from src.service import RetrievalService

def main():
    print("Loading retrieval system...")
    service = RetrievalService()
    print("System ready.")

    while True:
        query = input("\nEnter a question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        response = service.search(query)

        print(f"Latency: {response['latency_ms']:.2f} ms")
        print(f"Reranked: {response['reranked']}")

        for rank, result in enumerate(response["results"], 1):
            print(f"{rank}. {result['text']}")
            print(f"   Score: {result['score']:.4f}")

if __name__ == "__main__":
    main()