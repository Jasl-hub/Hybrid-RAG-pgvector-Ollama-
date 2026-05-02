import re
import os
import tempfile
from datetime import datetime
from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HierarchicalChunker
from docling.datamodel.document import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from pypdf import PdfReader, PdfWriter
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from docling.datamodel.pipeline_options import RapidOcrOptions


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

class ParsedChunk(BaseModel):
    """
    Data structure representing a document chunk.
    """
    text: str
    metadata: dict

class DocParserService:
    """
    Service to process files using Docling.
    Extracts text, preserves tables/structure, and applies Hierarchical Chunking.
    """
    def __init__(self):
        # Initialize docling converter (Supports PDF, DOCX, HTML, PPTX, etc.)
        # 1. Configure Pipeline Options for Scanned Docs & Math
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True           # CRITICAL: True = Forces OCR for scanned documents
        pipeline_options.generate_page_images = False  # Set to True if you need multimodal later
        pipeline_options.do_table_structure = True  # Disable table parsing — heavy RAM usage, causes bad_alloc
        pipeline_options.images_scale = 1.0          # Don't upscale images — reduces memory pressure

        pipeline_options.ocr_options = RapidOcrOptions()
        
        # 2. Apply the options specifically to the PDF format
        self.converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.IMAGE, InputFormat.DOCX],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

        # We use Hierarchical Chunker to preserve semantic boundaries (Headers, Paragraphs, Lists)
        # min_chunk_len raised to 150 to avoid over-splitting (was producing ~112 chunks for 18 pages)
        self.chunker = HierarchicalChunker(
            min_chunk_len=150,   # Don't create chunks smaller than 150 chars
            max_chunk_len=1000,  # Cap chunk size to keep context window manageable
            merge_peers=True,    # Merge sibling chunks that are too small
        )

    def extract_metadata_from_filename(self, filename: str) -> Dict[str, Any]:
        """
        Extracts date and location from filename.
        Expected patterns:
        - YYYY-MM-DD_Location_Name
        - Name_Location_YYYY-MM-DD
        - etc.
        """
        metadata = {
            "filename": filename,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "location": "Unknown"
        }

        # Look for YYYY-MM-DD or DD-MM-YYYY
        date_pattern = r"(\d{4}-\d{2}-\d{2})|(\d{2}-\d{2}-\d{4})"
        date_match = re.search(date_pattern, filename)
        if date_match:
            metadata["date"] = date_match.group(0)

        # Simple location extraction: assume it's between underscores if present
        # e.g., 2023-10-27_London_Report.pdf -> London
        parts = re.split(r"[_ \-\.]", filename)
        # Filter out date parts and file extensions
        potential_locations = [
            p for p in parts
            if p and not re.match(r"\d+", p)
            and p.lower() not in ["pdf", "docx", "html", "txt"]
        ]

        if potential_locations:
            # Take the first non-numeric part as location for now
            metadata["location"] = potential_locations[0]

        return metadata

    # FIX 2: Filter out noise/TOC chunks that are too short or purely navigational
    def is_valid_chunk(self, text: str) -> bool:
        # Raised threshold from 50 → 100 to filter more aggressively
        if len(text.strip()) < 100:
            return False
        text_lower = text.lower().strip()
        # Filter pure navigation chunks that contain only TOC markers and no real content
        if all(phrase in text_lower for phrase in ["summary", "exercises"]) and len(text) < 200:
            return False
        return True

    # FIX 3: Detect TOC chunks so retrieval can exclude them
    def is_toc_chunk(self, text: str, headings) -> bool:
        if headings:
            return False
        # TOC chunks typically have numbered section markers but no real prose
        section_markers = sum(1 for line in text.split("\n") if re.match(r"^\s*-?\s*\d+\.\d+", line))
        return section_markers >= 3

    # FIX 1: Extract page number robustly from docling chunk metadata
    def extract_page_no(self, chunk) -> Optional[int]:
        # Primary: use page_numbers if available
        if hasattr(chunk.meta, 'page_numbers') and chunk.meta.page_numbers:
            return chunk.meta.page_numbers[0]
        # Fallback: dig into doc_items provenance
        if hasattr(chunk.meta, 'doc_items') and chunk.meta.doc_items:
            item = chunk.meta.doc_items[0]
            if hasattr(item, 'prov') and item.prov:
                return item.prov[0].page_no
        return None

    def split_pdf_pages(self, file_path: str, batch_size: int = 10) -> List[str]:
        """
        Split large PDFs into page batches to avoid std::bad_alloc on heavy pages.
        Returns a list of temporary file paths — caller must delete them after use.

        Args:
            file_path:  Path to the source PDF.
            batch_size: Number of pages per batch (default 10).

        Returns:
            List of temp file paths, one per batch.
        """
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        batches = []

        for start in range(0, total_pages, batch_size):
            writer = PdfWriter()
            end = min(start + batch_size, total_pages)
            for page in reader.pages[start:end]:
                writer.add_page(page)

            # Write to a named temp file so Docling can open it by path
            tmp = tempfile.NamedTemporaryFile(
                suffix=".pdf", delete=False, prefix=f"batch_{start}_"
            )
            writer.write(tmp)
            tmp.close()
            batches.append(tmp.name)
            print(f"[DocParser] Created batch: pages {start+1}–{end} → {tmp.name}")

        return batches

    def _parse_single(self, file_path: str, extra_meta: dict) -> List[ParsedChunk]:
        """
        Internal: parse one PDF file (or batch) and return chunks.
        """
        result = self.converter.convert(file_path)
        docling_document = result.document

        chunks = self.chunker.chunk(docling_document)

        parsed_chunks = []
        last_heading = []  # FIX 4: track last seen heading for forward-fill

        for chunk in chunks:
            chunk_content = (
                chunk.export_to_markdown()
                if hasattr(chunk, 'export_to_markdown')
                else chunk.text
            )

            # FIX 2: Skip noise/useless chunks
            if not self.is_valid_chunk(chunk_content):
                continue

            headings = chunk.meta.headings if hasattr(chunk.meta, 'headings') else None

            # FIX 4: Forward-fill headings from previous chunk if missing
            if headings:
                last_heading = headings
            elif last_heading:
                headings = last_heading

            # FIX 3: Tag TOC chunks so retrieval layer can filter them
            chunk_type = "toc" if self.is_toc_chunk(chunk_content, headings) else "content"

            meta = {
                "headings": headings,
                "page_no": self.extract_page_no(chunk),  # FIX 1: robust page extraction
                "chunk_type": chunk_type,                 # FIX 3: toc vs content tag
                **extra_meta
            }

            parsed_chunks.append(ParsedChunk(text=chunk_content, metadata=meta))

        return parsed_chunks

    def parse_document(
        self,
        file_path: str | Path,
        original_filename: Optional[str] = None,
        batch_size: int = 10,
    ) -> List[ParsedChunk]:
        """
        Parses a document and returns a list of semantic chunks.
        Automatically splits large PDFs into page batches to avoid std::bad_alloc.

        Args:
            file_path:         Path to the document to parse.
            original_filename: Original filename for metadata extraction.
            batch_size:        Pages per batch when splitting (default 10).
        """
        file_path = str(file_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Extract extra metadata from filename
        extra_meta = {}
        if original_filename:
            extra_meta = self.extract_metadata_from_filename(original_filename)
        else:
            extra_meta = self.extract_metadata_from_filename(Path(file_path).name)

        # Only split PDFs — DOCX/IMAGE go through directly
        is_pdf = file_path.lower().endswith(".pdf")

        if is_pdf:
            batch_paths = self.split_pdf_pages(file_path, batch_size=batch_size)
        else:
            batch_paths = [file_path]

        all_chunks: List[ParsedChunk] = []
        temp_files_to_clean = batch_paths if is_pdf else []

        try:
            for i, batch_path in enumerate(batch_paths):
                print(f"[DocParser] Processing batch {i+1}/{len(batch_paths)}: {batch_path}")
                try:
                    chunks = self._parse_single(batch_path, extra_meta)
                    all_chunks.extend(chunks)
                    print(f"[DocParser] Batch {i+1} → {len(chunks)} chunks")
                except Exception as e:
                    # Log and skip failed batches rather than crashing the whole job
                    print(f"[DocParser] WARNING: Batch {i+1} failed — {e}. Skipping.")
                    continue
        finally:
            # Clean up temp batch files
            for tmp_path in temp_files_to_clean:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        print(f"[DocParser] Total chunks parsed: {len(all_chunks)}")
        return all_chunks


if __name__ == "__main__":
    doc_parser = DocParserService()
    parsed_chunks = doc_parser.parse_document(r"C:\Users\Admin\Desktop\Rag_pgvector\docs\keph103.pdf")
    print(f"Chunks created: {len(parsed_chunks)}")
    for i, chunk in enumerate(parsed_chunks[4:10]):
        print(f"--- Chunk {i} ---")
        print(f"Metadata: {chunk.metadata}")
        print(f"Text Snippet: {chunk.text[:1000]}...")
        
    
# set HF_HUB_OFFLINE = "1"

# set TRANSFORMERS_OFFLINE = "1"