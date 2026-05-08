import arxiv
import json

def fetch_papers(topic: str, max_results: int = 20) -> list[dict]:
    """
    Fetch papers from ArXiv on a given topic.
    Returns a list of paper dicts — this becomes your 'dataset'.
    """
    client = arxiv.Client()
    
    search = arxiv.Search(
        query=f'ti:"{topic}" OR abs:"{topic}"',
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    
    papers = []
    for result in client.results(search):
        papers.append({
            "id": result.entry_id.split("/")[-1],
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "abstract": result.summary,
            "year": result.published.year,
            "url": result.entry_id
        })
    
    return papers


# Test it directly
if __name__ == "__main__":
    papers = fetch_papers("retrieval augmented generation", max_results=5)
    print(f"Fetched {len(papers)} papers\n")
    print("First paper:")
    print(f"  Title: {papers[0]['title']}")
    print(f"  Year:  {papers[0]['year']}")
    print(f"  Abstract preview: {papers[0]['abstract'][:150]}...")