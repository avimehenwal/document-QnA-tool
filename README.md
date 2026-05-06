# Document-QnA-tool

## Setup

Requirements:
- Python 3.x

## Technologies Used
- Python 3.x
- LangChain
- ChromaDB
- Poetry - discardeed due to torch installation issues, see [Issues Faced](#issues-faced)


### Activating Python Virtual Environment
1. Navigate to the project directory:
2. Activate the virtual environment:

```bash
source venv/bin/activate
```

### Running the Project
1. Ensure the virtual environment is activated.
2. Run the main script:

```bash
python src/main.py
```

## Demo

![Demo](./assets/demo.png)

## High-Level Design
Below is a high-level design diagram for the Document-QnA Tool:

```mermaid
graph TD
    A[User] -->|Activates| B[Python Virtual Environment]
    B -->|Runs| C[Document-QnA Tool]
    C -->|Processes| D[Documents]
    D -->|Generates| E[Answers]
    E -->|Returns| A[User]
```
