import React, { useRef, useState } from "react";
import { ArchiveRestore, Download, FolderUp, ImagePlus, Layers, Play, Plus, Trash2, Zap } from "lucide-react";
import type { FieldItem, Replicate } from "../types";

interface Props {
  replicates: Replicate[];
  activeReplicate: Replicate | null;
  fields: FieldItem[];
  activeFieldId: number | null;
  analyzing: boolean;
  batchProgress: string | null;
  useCellpose: boolean;
  onToggleCellpose: (v: boolean) => void;
  onSelectReplicate: (id: number) => void;
  onCreateReplicate: (name: string) => void;
  onDeleteReplicate: (id: number) => void;
  onBackupReplicate: (id: number) => void;
  onImportBackup: (file: File) => void;
  onUploadFiles: (files: File[]) => void;
  onSelectField: (id: number) => void;
  onDeleteField: (id: number) => void;
  onAnalyzeCurrent: () => void;
  onAnalyzeAll: () => void;
}

export const Sidebar: React.FC<Props> = ({
  replicates,
  activeReplicate,
  fields,
  activeFieldId,
  analyzing,
  batchProgress,
  useCellpose,
  onToggleCellpose,
  onSelectReplicate,
  onCreateReplicate,
  onDeleteReplicate,
  onBackupReplicate,
  onImportBackup,
  onUploadFiles,
  onSelectField,
  onDeleteField,
  onAnalyzeCurrent,
  onAnalyzeAll,
}) => {
  const [newRepName, setNewRepName] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const backupInputRef = useRef<HTMLInputElement>(null);

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    const name = newRepName.trim() || `REPLICATE ${replicates.length + 1}`;
    onCreateReplicate(name);
    setNewRepName("");
  };

  return (
    <aside className="w-full bg-slate-900 border-r border-slate-800 flex flex-col h-full overflow-hidden">
      {/* Replicates */}
      <div className="p-3 border-b border-slate-800">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
          <Layers className="w-3.5 h-3.5 text-cyan-400" />
          Replicates
        </div>
        <form onSubmit={handleCreate} className="flex gap-1.5 mb-2">
          <input
            value={newRepName}
            onChange={(e) => setNewRepName(e.target.value)}
            placeholder={`REPLICATE ${replicates.length + 1}`}
            className="flex-1 bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs text-slate-100 focus:outline-none focus:border-cyan-500"
          />
          <button
            type="submit"
            className="px-2 py-1 bg-cyan-600 hover:bg-cyan-500 rounded text-xs font-medium text-white flex items-center gap-1"
            title="Create Replicate"
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
        </form>
        <div className="max-h-28 overflow-y-auto space-y-1">
          {replicates.map((r) => (
            <div
              key={r.id}
              onClick={() => onSelectReplicate(r.id)}
              className={`group flex items-center justify-between px-2 py-1.5 rounded text-xs cursor-pointer transition ${
                activeReplicate?.id === r.id
                  ? "bg-cyan-600/20 text-cyan-300 border border-cyan-500/40"
                  : "hover:bg-slate-800 text-slate-300"
              }`}
            >
              <span className="truncate font-medium">
                {r.name} <span className="text-slate-500">({r.field_count ?? 0})</span>
              </span>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onDeleteReplicate(r.id);
                }}
                className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-red-400 p-0.5"
                title="Delete Replicate"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-1.5 mt-2 pt-2 border-t border-slate-800/80">
          <button
            disabled={!activeReplicate}
            onClick={() => activeReplicate && onBackupReplicate(activeReplicate.id)}
            className="flex items-center justify-center gap-1 py-1 px-2 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-[11px] font-medium text-cyan-300 border border-slate-700"
            title="Download full replicate backup (.zip with images, grid, and all cell labels)"
          >
            <Download className="w-3 h-3" />
            Save .zip
          </button>
          <button
            onClick={() => backupInputRef.current?.click()}
            className="flex items-center justify-center gap-1 py-1 px-2 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-medium text-emerald-300 border border-slate-700"
            title="Import & merge a replicate backup (.zip) without overwriting existing work"
          >
            <ArchiveRestore className="w-3 h-3" />
            Import .zip
          </button>
        </div>
        <input
          ref={backupInputRef}
          type="file"
          accept=".zip,application/zip"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onImportBackup(f);
            e.target.value = "";
          }}
        />
      </div>

      {/* Upload Controls */}
      <div className="p-3 border-b border-slate-800 space-y-2">
        <div className="grid grid-cols-2 gap-1.5">
          <button
            disabled={!activeReplicate}
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-100 border border-slate-700"
          >
            <ImagePlus className="w-3.5 h-3.5 text-emerald-400" />
            Upload Images
          </button>
          <button
            disabled={!activeReplicate}
            onClick={() => folderInputRef.current?.click()}
            className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-100 border border-slate-700"
          >
            <FolderUp className="w-3.5 h-3.5 text-amber-400" />
            Upload Folder
          </button>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.length) onUploadFiles(Array.from(e.target.files));
            e.target.value = "";
          }}
        />
        <input
          ref={folderInputRef}
          type="file"
          multiple
          // @ts-expect-error webkitdirectory is supported in Chromium/Edge
          webkitdirectory=""
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            if (e.target.files?.length) onUploadFiles(Array.from(e.target.files));
            e.target.value = "";
          }}
        />

        {/* Engine Toggle + Analyze Buttons */}
        <label className="flex items-center justify-between text-[11px] text-slate-400 pt-1">
          <span>Use Cellpose AI (GPU)</span>
          <input
            type="checkbox"
            checked={useCellpose}
            onChange={(e) => onToggleCellpose(e.target.checked)}
            className="accent-cyan-500"
          />
        </label>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            disabled={!fields.some((f) => f.id === activeFieldId) || analyzing}
            onClick={onAnalyzeCurrent}
            className="flex items-center justify-center gap-1 py-1.5 px-2 rounded bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-xs font-semibold text-white"
          >
            <Play className="w-3.5 h-3.5" />
            Analyze Field
          </button>
          <button
            disabled={!fields.length || analyzing}
            onClick={onAnalyzeAll}
            className="flex items-center justify-center gap-1 py-1.5 px-2 rounded bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-semibold text-white"
          >
            <Zap className="w-3.5 h-3.5" />
            Analyze All
          </button>
        </div>

        {batchProgress && (
          <div className="text-[11px] text-cyan-300 bg-cyan-950/50 border border-cyan-800/50 rounded px-2 py-1 animate-pulse">
            {batchProgress}
          </div>
        )}
      </div>

      {/* Field List */}
      <div className="flex-1 overflow-y-auto p-2 space-y-1">
        <div className="px-1 py-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          Fields ({fields.length})
        </div>
        {fields.length === 0 && (
          <div className="text-xs text-slate-500 px-2 py-6 text-center">
            Upload microscope images (single, multi-select, or entire folder) to begin.
          </div>
        )}
        {fields.map((f) => (
          <div
            key={f.id}
            onClick={() => onSelectField(f.id)}
            className={`group flex items-center justify-between px-2.5 py-2 rounded-md cursor-pointer border transition ${
              activeFieldId === f.id
                ? "bg-slate-800 border-cyan-500/60 text-white"
                : "bg-slate-900/50 border-transparent hover:bg-slate-800/70 text-slate-300"
            }`}
          >
            <div className="min-w-0">
              <div className="text-xs font-semibold truncate">{f.name}</div>
              <div className="text-[10px] text-slate-400 truncate">
                {f.grid_rows}×{f.grid_cols} •{" "}
                {f.status === "analyzed" || f.total_rbcs > 0 ? (
                  <span className="text-emerald-400 font-medium">{f.total_rbcs} RBCs</span>
                ) : (
                  <span className="text-slate-500">Pending</span>
                )}
              </div>
            </div>
            <button
              onClick={(e) => {
                e.stopPropagation();
                onDeleteField(f.id);
              }}
              className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-red-400 p-1"
              title="Delete Field"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        ))}
      </div>
    </aside>
  );
};
