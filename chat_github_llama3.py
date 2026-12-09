from collections import deque
from tqdm import tqdm
import embedchain.loaders.github as github_module
import tempfile
import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st

from embedchain import App
from embedchain.loaders.github import GithubLoader


class FilteredGithubLoader(GithubLoader):

    ALLOWED_EXTENSIONS = {
        ".py", ".js", ".jsx", ".ts", ".tsx",
        ".html", ".css", ".scss",
        ".md", ".mdx", ".txt",
        ".json", ".yaml", ".yml", ".toml",
        ".xml", ".sql", ".sh",
        ".java", ".cpp", ".c", ".h", ".hpp",
        ".go", ".rs", ".rb", ".php",
        ".vue", ".svelte", ".ipynb"
    }

    SKIP_DIRECTORIES = {
        ".git", "node_modules", "__pycache__",
        "__snapshots__", ".venv", "venv",
        "dist", "build", "coverage",
        ".next", ".turbo"
    }

    def _get_github_repo_data(
        self,
        repo_name: str,
        branch_name: str = None,
        file_path: str = None
    ) -> list:

        data = []
        repo = self.client.get_repo(repo_name)

        if file_path:
            contents = [repo.get_contents(file_path)]
        else:
            contents = deque(
                repo.get_contents("", ref=branch_name)
                if branch_name
                else repo.get_contents("")
            )

        processed = 0
        max_files = 100

        with tqdm(desc="Loading useful files", unit="file") as progress:

            while contents and processed < max_files:

                item = contents.popleft()

                if item.type == "dir":

                    folder_name = item.path.split("/")[-1]

                    if folder_name in self.SKIP_DIRECTORIES:
                        continue
                    try:
                        sub_contents = (
                            repo.get_contents(item.path, ref=branch_name)
                            if branch_name
                            else repo.get_contents(item.path)
                        )
                        contents.extend(sub_contents)
                    except Exception as e:
                        print(f"Skipping directory {item.path}: {e}")
                    continue
                if item.name in {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock"}:
                    continue

                extension = "." + item.path.split(".")[-1].lower() if "." in item.path else ""

                if extension not in self.ALLOWED_EXTENSIONS:
                    continue

                if item.size > 100_000:
                    continue

                try:
                    file_text = item.decoded_content.decode("utf-8", errors="ignore")

                    data.append({
                        "content": github_module.clean_string(file_text),
                        "meta_data": {
                            "url": item.html_url,
                            "path": item.path
                        }
                    })

                    processed += 1
                    progress.update(1)

                except Exception as e:
                    print(f"Skipping file {item.path}: {e}")
                    continue

        return data

# -------------------------------
# GitHub Loader
# -------------------------------

def get_loader():
    github_token = os.getenv("GITHUB_TOKEN")

    if not github_token:
        raise ValueError("GitHub token not found!")

    return FilteredGithubLoader(
        config={"token": github_token}
    )


# Initialize loader only once per Streamlit session
if "loader" not in st.session_state:
    st.session_state.loader = get_loader()


# -------------------------------
# Ollama + Embedchain Configuration
# -------------------------------

def embedchain_bot(db_path):
    return App.from_config(
        config={
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": "gemma2:2b",
                    "max_tokens": 500,
                    "temperature": 0.5,
                    "stream": True,
                    "number_documents": 5,
                    "base_url": "http://127.0.0.1:11434"
                }
            },

            "vectordb": {
                "provider": "chroma",
                "config": {
                    "dir": db_path
                }
            },

            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": "nomic-embed-text",
                    "base_url": "http://127.0.0.1:11434"
                }
            }
        }
    )


# -------------------------------
# Database
# -------------------------------

def make_db_path():
    db_path = "./chroma_db"
    os.makedirs(db_path, exist_ok=True)
    return db_path

if "app" not in st.session_state:
    st.session_state.app = embedchain_bot(make_db_path())


# -------------------------------
# Streamlit Interface
# -------------------------------

st.title("Chat with GitHub Repository 💬")

st.caption(
    "Chat with GitHub repositories using Gemma 2 and Ollama."
)

git_repo = st.text_input(
    "Enter GitHub repository (owner/repository)",
    placeholder="streamlit/streamlit"
)

if st.button("Add Repository"):

    if not git_repo.strip():
        st.warning("Please enter a GitHub repository.")

    elif git_repo.strip() in st.session_state.get("repos", []):
        st.info("This repository has already been added.")

    else:
        try:
            with st.spinner("Adding repository to knowledge base..."):

                repo = git_repo.strip().rstrip("/")
                
                # Accept either owner/repo or a GitHub URL
                repo = repo.replace(
                    "https://github.com/", ""
                ).replace("http://github.com/", "")

                repo = repo.removesuffix(".git")

                st.session_state.app.add(
                    "repo:" + repo + " type:repo",
                    data_type="github",
                    loader=st.session_state.loader
                )

                if "repos" not in st.session_state:
                    st.session_state.repos = []

                st.session_state.repos.append(git_repo.strip())

            st.success("Repository added successfully!")

        except Exception as e:
            st.error(f"Unable to add repository: {e}")


# -------------------------------
# Chat Interface
# -------------------------------

prompt = st.text_input("Ask a question about the repository")

if st.button("Ask"):

    if prompt.strip():
        try:
            with st.spinner("Generating answer..."):
                answer = st.session_state.app.chat(prompt)

            st.write(answer)

        except Exception as e:
            st.error(f"Unable to generate answer: {e}")
