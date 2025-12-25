import requests
import json

def query_api(query_text):
    url = "http://localhost:5000/search"  # API endpoint
    headers = {"Content-Type": "application/json"}
    data = json.dumps({"query_text": query_text})
    
    try:
        response = requests.post(url, headers=headers, data=data)
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"API request failed with status code {response.status_code}"}
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

if __name__ == "__main__":
    query_text = input("Enter your query: ")
    result = query_api(query_text)
    
    print("\nTop 3 Similar Documents:")
    for idx, doc in enumerate(result.get("results", []), start=1):
        print(f"\nDocument {idx}:")
        print(f"ID: {doc['id']}")
        print(f"Text: {doc['text']}")
        print(f"Description: {doc['description']}")
        print(f"Label: {doc['label']}")
        print(f"Constraints: {doc['constraints']}")
        print(f"Similarity: {doc['similarity']:.4f}")
        print("-" * 50)
