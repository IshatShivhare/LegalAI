import fitz  # PyMuPDF

def search_word_in_pdf(file_path, search_word, context_chars=30):
    doc = fitz.open(file_path)

    # Combine all pages' text into one large string
    full_text = ""
    for page in doc:
        full_text += page.get_text()

    # Search the full text
    index = 0
    while True:
        index = full_text.lower().find(search_word.lower(), index)
        if index == -1:
            break
        
        # Extract context around the search word
        # start = max(index - context_chars, 0)
        end = min(index + len(search_word) + context_chars, len(full_text))
        context = full_text[index:end]
        
        print(f"...{context}...\n")
        index += len(search_word)

    doc.close()

# Example usage
find_str = " by the Repealing and Amending Act, 1914 (10 of 1914) s. 3 and schedule II"
search_word_in_pdf("./data/raw/The Indian Stamp Act, 1899.pdf", find_str, context_chars=5000)