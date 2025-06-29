def text_append(data):
    combined_text = ""
    for obj in data:
        combined_text += obj["text"] + " "
    
    return combined_text.strip()

json_list = [
    {
      "act": "Consumer Protection Act, 2019",
      "section_id": "",
      "title": "",
      "text": "(i) complaints where the value of the goods or services paid as consideration exceeds rupees ten crore: Provided that where the Central Government deems it necessary so to do, it may prescribe such other value, as it deems fit;",
      "metadata": "",
      "is_complete": True,
      "is_partial_start": False,
      "is_partial_end": False,
      "chunk_number": 7,
      "chunk_position": "middle"
    },
    {
      "act": "Consumer Protection Act, 2019",
      "section_id": "",
      "title": "",
      "text": "(ii) complaints against unfair contracts, where the value of goods or services paid as consideration exceeds ten crore rupees;",
      "metadata": "",
      "is_complete": True,
      "is_partial_start": False,
      "is_partial_end": False,
      "chunk_number": 7,
      "chunk_position": "middle"
    },
    {
      "act": "Consumer Protection Act, 2019",
      "section_id": "",
      "title": "",
      "text": "(iii) appeals against the orders of any State Commission;",
      "metadata": "",
      "is_complete": True,
      "is_partial_start": False,
      "is_partial_end": False,
      "chunk_number": 7,
      "chunk_position": "middle"
    },
    {
      "act": "Consumer Protection Act, 2019",
      "section_id": "",
      "title": "",
      "text": "(iv) appeals against the orders of the Central Authority; and",
      "metadata": "",
      "is_complete": True,
      "is_partial_start": False,
      "is_partial_end": False,
      "chunk_number": 7,
      "chunk_position": "middle"
    }
    ]

print(text_append(json_list))