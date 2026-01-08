import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional
import PyPDF2
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv(override=True)


#Main class to Analyze the CV

class PDFReader:
    def __init__(self, api_key: Optional[str] = None):
        api_key = api_key or os.getenv("OPENAI_API_KEY")

        self.client = OpenAI(api_key=api_key)

        if not self.client.api_key:
            raise ValueError("OpenAI API Key is Required!")



    # Extract Text

    def extract_text(self, pdf_path: Path) -> str:
        try:
            file = Path(pdf_path)

            with open(file, "rb") as f:
                reader = PyPDF2.PdfFileReader(f)

                text: str = ''

                for page in reader.pages:
                    text += page.extract_text() + '\n'

                return text.strip()
        except Exception as e:
            raise Exception(f'Error with the PDF: {e}')


    # Chunk Text (Break up the text)

    def chunk_text(self, text:str, chunk_size:int = 4000) -> List[str]:
        words = text.split()

        chunks = []

        current_chunk = []
        current_size = 0

        for word in words:
            if current_size + len(word) +1 > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))

                current_chunk = [word]
                current_size = len(word)

            else:
                current_chunk.append(word)
                current_size += len(word) + 1

        if current_chunk:
                chunks.append(' '.join(current_chunk))

        return chunks

    # Summarize the chunks

    def summarize_chunk(self, chunk:str, max_length:int = 200) -> str:
        try:
            # noinspection PyTypeChecker
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": f"Summarize the following text in {max_length} words or less. Focus on key points and main ideas:"
                    },
                    {"role": "user", "content": chunk}
                ],
                max_tokens=300,
                temperature=0.3
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            return f"Error summarizing chunk: {e}"

    # Summarize the PDF

    def summarize_pdf(self, pdf_path:str, max_length:int = 200, chunk_size:int=4000) -> str:
        print(f'Summarizing the text from: {pdf_path}')
        text = self.extract_text(pdf_path)

        if not text.strip():
            return 'No PDF found... Go find one'

        print(f'Length of extracted text: {len(text)}')

        if len(text) <= chunk_size:
            return self.summarize_chunk(text, max_length)

        chunks = self.chunk_text(text, chunk_size)

        summaries = []

        for i, chunk in enumerate(chunks, 1):
            chunk_max_length = max_length // len(chunks)

            summary = self.summarize_chunk(chunk, chunk_max_length)
            summaries.append(summary)

        combined_output = ' '.join(summaries)

        if len(combined_output) > max_length:
            return self.summarize_chunk(combined_output, max_length)

        return combined_output

def main():
    parser = argparse.ArgumentParser(description='ResumeReaderAI')
    parser.add_argument("pdf_path", help="Path to PDF file")
    parser.add_argument("-l", "--max-length", type=int, default=200,
                        help="Maximum summary length in words (default: 200)")
    parser.add_argument("-c", "--chunk-size", type=int, default=4000,
                        help="Text chunk size for processing (default: 4000)")
    parser.add_argument("-o", "--output", help="Output file path (optional)")
    parser.add_argument("--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)")

    args = parser.parse_args()

    pdf_file = Path(args.pdf_path)

    if not pdf_file.exists():
        print('No PDF file')
        sys.exit(1)

    try:
        read_cv = PDFReader(api_key=args.api_key)

        summary = read_cv.summarize_pdf(
            args.pdf_path,
            max_length=args.max_length,
            chunk_size=args.chunk_size
        )
        print(summary)

        if args.output:
            output_file = Path(args.output)
            with open(output_file, 'w', encoding= 'utf-8') as files:
                files.write(summary)
    except Exception as e:
        print(f'ERROR:{e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
