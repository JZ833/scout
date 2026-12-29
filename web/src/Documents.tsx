import { useCallback, useEffect, useRef, useState } from "react";
import { listDocuments, readFolder, upload } from "./api";
import type { IndexedDocument } from "./types";

interface Props {
  onChange: (documents: IndexedDocument[]) => void;
}

/** What Scout can read, and ways to give it more. */
export function Documents({ onChange }: Props) {
  const [documents, setDocuments] = useState<IndexedDocument[] | null>(null);
  const [busy, setBusy] = useState("Loading documents");
  const [error, setError] = useState("");
  const picker = useRef<HTMLInputElement>(null);

  const work = useCallback(
    async (label: string, job?: () => Promise<void>) => {
      setBusy(label);
      setError("");
      try {
        await job?.();
        const found = await listDocuments();
        setDocuments(found);
        onChange(found);
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setBusy("");
      }
    },
    [onChange],
  );

  useEffect(() => void work("Loading documents"), [work]);

  async function addFiles(files: File[]) {
    await work("Reading and checking your files", async () => {
      for (const file of files) await upload(file);
    });
  }

  return (
    <section className="documents" aria-labelledby="documents-title">
      <h2 id="documents-title">Documents</h2>
      {documents?.length === 0 && <p className="note">Nothing to search yet. Add a file, or read the documents folder.</p>}
      <ul>
        {documents?.map((d) => (
          <li key={d.name}>
            {d.name} <span>{d.passages === 1 ? "1 passage" : `${d.passages} passages`}</span>
          </li>
        ))}
      </ul>
      <div className="actions">
        <button type="button" disabled={!!busy} onClick={() => picker.current?.click()}>
          Add files
        </button>
        <button type="button" disabled={!!busy} onClick={() => work("Reading and checking the folder", readFolder)}>
          Read folder again
        </button>
        <input
          ref={picker}
          id="file-picker"
          type="file"
          hidden
          multiple
          accept=".pdf,.md,.txt"
          onChange={(e) => {
            const files = [...(e.target.files ?? [])];
            e.target.value = ""; // so the same file can be picked again
            if (files.length) void addFiles(files);
          }}
        />
        <span role="status" className="note">{busy && `${busy}…`}</span>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </section>
  );
}
