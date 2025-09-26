import uuid
import re
from pathlib import Path

from docling_core.types.doc import TableItem, TextItem, SectionHeaderItem ,ListItem
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from langchain.text_splitter import TextSplitter

IMAGE_RESOLUTION_SCALE = 2.0

_pipeline_options = PdfPipelineOptions()
_pipeline_options.images_scale = IMAGE_RESOLUTION_SCALE
_pipeline_options.generate_page_images = True
_pipeline_options.generate_picture_images = True
_pipeline_options.do_code_enrichment = True
_pipeline_options.do_formula_enrichment = True


class PDFParser(object):
    doc_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=_pipeline_options)
        }
    )

    def __init__(self, doc_path: str, text_splitter: TextSplitter) -> None:
        path = Path(doc_path)
        if not path.exists():
            raise FileNotFoundError()
        self.path = path
        self.doc_filename = self.path.name.split(".")[0]
        self.text_splitter = text_splitter

        self.chunks = []
        self.chunk_id_counter = 0


    def convert(self):
        self.parsed_doc = PDFParser.doc_converter.convert(self.path)
        self.all_elements = list(self.parsed_doc.document.iterate_items())

    def convert_table_to_mkd(self, table):
        try:
            return table.export_to_dataframe(doc=self.parsed_doc.document).to_markdown()
        except Exception as e:
            print(e)
            return None


    def create_table_map(self):

        self.table_map = {}
        self.caption_map = {}
        self.element_to_id_map = {}
        table_counter = 0

        for element, _ in self.all_elements:
            if isinstance(element, TableItem):
                table_counter += 1
                table_key = f"table_{table_counter}"

                unique_id = uuid.uuid4()
                self.table_map[table_key] = unique_id
                self.element_to_id_map[id(element)] = unique_id

            elif isinstance(element, TextItem):
                match = re.match(r'^\s*(Table\s+(\d+[:\.]?))\s*(.*)', element.text, re.IGNORECASE)
                if match:
                    table_num = match.group(2).strip(':.')
                    caption_text = element.text.strip()
                    caption_key = f"table_{table_num}"
                    self.caption_map[caption_key] = {
                        "text": caption_text,
                        "element_id": id(element)
                    }

    def vecotrize_captions(self):
        for table_key, caption_info in self.caption_map.items():
            table_id = self.table_map.get(table_key)
            if not table_id: continue
            
            self.chunk_id_counter += 1
            self.chunks.append({
                "id": uuid.uuid4(),
                "text": caption_info['text'],
                "metadata": {
                    "source_document": self.doc_filename,
                    "element_type": "caption",
                    "describes_table_id": table_id
                }
            })

    def create_chunks(self):
        self.convert()
        table_store = {}
        self.create_table_map()
        processed_caption_element_ids = {v['element_id'] for v in self.caption_map.values()}
        table_num_to_id = {v: k for k, v in self.table_map.items()}

        for element, _ in self.all_elements:
            if id(element) in processed_caption_element_ids:
                continue

            if isinstance(element, TableItem):

                unique_id = self.element_to_id_map.get(id(element))
                if not unique_id: continue
                
                table_markdown = self.convert_table_to_mkd(element)
                if not table_markdown: continue
                
                table_key = table_num_to_id.get(unique_id)
                caption = self.caption_map.get(table_key, {}).get("text", "")

                table_store[unique_id] = {
                    "content": table_markdown,
                    "caption": caption
                }

            elif isinstance(element, (TextItem, SectionHeaderItem, ListItem)):
                text_content = element.text.strip()
                
                references = re.findall(r'Table\s+(\d+)', text_content, re.IGNORECASE)
                ref_links = [self.table_map.get(f"table_{num}") for num in references if self.table_map.get(f"table_{num}")]

                docs = self.text_splitter.create_documents([element.text])
                
                for doc in docs:
                    self.chunk_id_counter += 1
                    self.chunks.append({
                        "id": uuid.uuid4(),
                        "text": doc.page_content,
                        "metadata": {
                            "source_document": self.doc_filename,
                            "page_number": getattr(element, 'page_no', -1),
                            "element_type": type(element).__name__,
                            "refers_to_tables": ref_links
                        }
                    })
                
        self.vecotrize_captions()

        return self.chunks, table_store