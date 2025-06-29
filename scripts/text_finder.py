import fitz  # PyMuPDF

def search_word_in_pdf(file_path, search_word, context_chars=30):
    doc = fitz.open(file_path)
    
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        index = 0
        while True:
            index = text.lower().find(search_word.lower(), index)
            if index == -1:
                print("Not found")
                break
            
            start = max(index - context_chars, 0)
            end = index + len(search_word) + context_chars
            context = text[start:end]
            
            print(f"Page {page_num}:\n...{context}...\n")
            index += len(search_word)
    
    doc.close()

find_str = "contract, which is unfair to any consumer, to be null and void."
search_word_in_pdf("./data/raw/Consumer Protection Act, 2019.pdf", find_str, context_chars=250)