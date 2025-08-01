import pandas as pd
import numpy as np

from langchain_community.document_loaders import TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

import gradio as gr

books = pd.read_csv("books_with_emotions.csv")

books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"


books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpg",
    books["large_thumbnail"]
)

raw_document = TextLoader("tagged_description.txt", encoding="utf-8").load()
text_splitter = CharacterTextSplitter(separator="\n", chunk_size=1, chunk_overlap=0)
documents = text_splitter.split_documents(raw_document)
db_books = Chroma.from_documents(documents=documents, embedding=OllamaEmbeddings(model="granite-embedding"))

def retreive_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16
) -> pd.DataFrame:
    recs = db_books.similarity_search(query=query, k=initial_top_k)

    book_list = [ int(rec.page_content.split('"')[1].split()[0].strip()) if len(rec.page_content.split('"')) > 1
                 else int(rec.page_content.split()[0].strip())
                 for rec in recs]

    book_recs = books[books["isbn13"].isin(book_list)].head(final_top_k)


    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category][:final_top_k]
    else:
        book_recs = book_recs.head(final_top_k)

    
    if tone == "Happy":
        book_recs.sort_values(by="joy", ascending=False, inplace=True)
    
    if tone == "Surprising":
        book_recs.sort_values(by="surprise", ascending=False, inplace=True)

    if tone == "Anger":
        book_recs.sort_values(by="anger", ascending=False, inplace=True)

    if tone == "Susspencefull":
        book_recs.sort_values(by="fear", ascending=False, inplace=True)

    if tone == "Sad":
        book_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return book_recs


def recommend_books(
        query: str,
        category: str,
        tone: str
):
    recommendations = retreive_semantic_recommendations(query=query, category=category, tone=tone)

    results = []

    for _, row in recommendations.iterrows():
        description = row["description"]

        truncated_desc_split = description.split()

        truncated_desc = " ".join(truncated_desc_split[:30]) + "..."

        authors_split = row["authors"].split(";")
        if len(authors_split) ==2:
            authors = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors = f"{','.join(authors_split[:-1])} and {authors_split[-1]}"
        else:
            authors = row["authors"]

        caption = f"{row["title"]} by {authors}: {truncated_desc}"

        results.append((row["large_thumbnail"], caption))

    return results



categories = ["All"] + sorted(books["simple_categories"].unique())
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

with gr.Blocks(theme = gr.themes.Glass()) as dashboard:
    gr.Markdown('# Semantic book recommender')

    with gr.Row():
        user_query = gr.Textbox(label = "Please enter a description of a book:",
                                placeholder = "e.g., A story about forgiveness")
        category_dropdown = gr.Dropdown(choices = categories, label = "Select a category:", value = "All")
        tone_dropdown = gr.Dropdown(choices = tones, label = "Select an emotional tone:", value = "All")
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    output = gr.Gallery(label = "Recommended books", columns = 8, rows = 2)

    submit_button.click(fn = recommend_books,
                        inputs = [user_query, category_dropdown, tone_dropdown],
                        outputs = output)





if __name__ == "__main__":
    dashboard.launch()