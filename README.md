Please update my index_data.py script to include robust logging so I can track the progress of the newly added PDFs in real-time. 

Specifically, do the following:
1. Add Python's logging configuration at the top of the file to output both to the console and to a file named "indexing_progress.log" (with UTF-8 encoding).
2. Find the loop or section in index_data.py where documents or PDFs from the docs folder are loaded, split, and added to the vector store.
3. Insert descriptive logging statements (e.g., logging.info()) inside that loop to track:
   - When a specific file starts processing.
   - Successful chunks/embeddings added or document counts completed.
   - Any errors encountered during individual file processing.
