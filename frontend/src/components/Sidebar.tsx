import React, { useRef, useState } from "react";
import { ArchiveRestore, Check, Download, FolderUp, ImagePlus, Layers, Pencil, Play, Plus, ScanSearch, Trash2, Zap } from "lucide-react";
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
  useBrowserGpu: boolean;
  browserGpuLabel: string;
  onToggleBrowserGpu: (v: boolean) => void;
  onSelectReplicate: (id: number) => void;
  onCreateReplicate: (name: string) => void;
  onRenameReplicate: (id: number, name: string) => void;
  onDeleteReplicate: (id: number) => void;
  onBackupReplicate: (id: number) => void;
  onImportBackup: (file: File) => void;
  onUploadFiles: (files: File[]) => void;
  onSelectField: (id: number) => void;
  onRenameField: (id: number, name: string) => void;
  onDeleteField: (id: number) => void;
  onAnalyzeCurrent: () => void;
  onAnalyzeAll: () => void;
  onScanDuplicates: () => void;
  scanningDuplicates: boolean;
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
  useBrowserGpu,
  browserGpuLabel,
  onToggleBrowserGpu,
  onSelectReplicate,
  onCreateReplicate,
  onRenameReplicate,
  onDeleteReplicate,
  onBackupReplicate,
  onImportBackup,
  onUploadFiles,
  onSelectField,
  onRenameField,
  onDeleteField,
  onAnalyzeCurrent,
  onAnalyzeAll,
  onScanDuplicates,
  scanningDuplicates,
}) => {
  const [newRepName, setNewRepName] = useState("");
  const [editingRepId, setEditingRepId] = useState<number | null>(null);
  const [editingRepText, setEditingRepText] = useState("");
  const [editingFieldId, setEditingFieldId] = useState<number | null>(null);
  const [editingFieldText, setEditingFieldText] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const backupInputRef = useRef<HTMLInputElement>(null);

  const commitRepRename = (id: number) => {
    const trimmed = editingRepText.trim();
    setEditingRepId(null);
    if (trimmed) onRenameReplicate(id, trimmed);
  };

  const commitFieldRename = (id: number) => {
    const trimmed = editingFieldText.trim();
    setEditingFieldId(null);
    if (trimmed) onRenameField(id, trimmed);
  };

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    const name = newRepName.trim() || `REPLICATE ${replicates.length + 1}`;
    onCreateReplicate(name);
    setNewRepName("");
  };

  return (
    <aside className="w-full hero-surface rounded-2xl flex flex-col h-full overflow-hidden">
      {/* Replicates */}
      <div className="p-3.5 border-b border-white/[0.06]">
        <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-400 mb-2.5">
          <Layers className="w-3.5 h-3.5 text-cyan-400" />
          Replicates
        </div>
        <form onSubmit={handleCreate} className="flex gap-1.5 mb-2.5">
          <input
            value={newRepName}
            onChange={(e) => setNewRepName(e.target.value)}
            placeholder={`REPLICATE ${replicates.length + 1}`}
            className="flex-1 bg-white/[0.04] border border-white/[0.08] rounded-full px-3 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-cyan-400/60 transition"
          />
          <button
            type="submit"
            className="w-7 h-7 bg-cyan-500 hover:bg-cyan-400 rounded-full text-xs font-medium text-white flex items-center justify-center shrink-0 shadow-md shadow-cyan-500/20 transition-all active:scale-95"
            title="Create Replicate"
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
        </form>
        <div className="max-h-28 overflow-y-auto space-y-1 pr-0.5">
          {replicates.map((r) => (
            <div
              key={r.id}
              onClick={() => editingRepId !== r.id && onSelectReplicate(r.id)}
              onDoubleClick={() => {
                setEditingRepId(r.id);
                setEditingRepText(r.name);
              }}
              className={`group flex items-center justify-between gap-1 px-3 py-1.5 rounded-xl text-xs cursor-pointer transition-all ${
                activeReplicate?.id === r.id
                  ? "bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-400/40 font-semibold"
                  : "hover:bg-white/[0.05] text-zinc-300"
              }`}
            >
              {editingRepId === r.id ? (
                <div className="flex items-center gap-1 flex-1 min-w-0" onClick={(e) => e.stopPropagation()}>
                  <input
                    autoFocus
                    value={editingRepText}
                    onChange={(e) => setEditingRepText(e.target.value)}
                    onBlur={() => commitRepRename(r.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") commitRepRename(r.id);
                      if (e.key === "Escape") setEditingRepId(null);
                    }}
                    className="flex-1 min-w-0 bg-black/40 border border-cyan-400/60 rounded-lg px-2 py-0.5 text-xs text-white focus:outline-none"
                  />
                  <button
                    onMouseDown={(e) => {
                      e.preventDefault();
                      commitRepRename(r.id);
                    }}
                    className="p-1 rounded-full bg-cyan-500/25 text-cyan-200 hover:bg-cyan-500/40"
                    title="Save name"
                  >
                    <Check className="w-3 h-3" />
                  </button>
                </div>
              ) : (
                <>
                  <span className="truncate" title="Double-click or click pencil to rename">
                    {r.name}{" "}
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded-full bg-white/[0.06] text-zinc-400 ml-1">
                      {r.field_count ?? 0}
                    </span>
                  </span>
                  <div className="flex items-center gap-0.5 shrink-0">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingRepId(r.id);
                        setEditingRepText(r.name);
                      }}
                      className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-cyan-300 p-1 rounded-full hover:bg-cyan-500/10 transition"
                      title="Rename Replicate"
                    >
                      <Pencil className="w-3 h-3" />
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteReplicate(r.id);
                      }}
                      className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-red-400 p-1 rounded-full hover:bg-red-500/10 transition"
                      title="Delete Replicate"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </>
              )}
            </div>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-1.5 mt-2.5 pt-2.5 border-t border-white/[0.06]">
          <button
            disabled={!activeReplicate}
            onClick={() => activeReplicate && onBackupReplicate(activeReplicate.id)}
            className="flex items-center justify-center gap-1 py-1.5 px-2.5 rounded-full bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-[11px] font-medium text-cyan-300 border border-white/[0.08] transition"
            title="Download full replicate backup (.zip with images, grid, and all cell labels)"
          >
            <Download className="w-3 h-3" />
            Save .zip
          </button>
          <button
            onClick={() => backupInputRef.current?.click()}
            className="flex items-center justify-center gap-1 py-1.5 px-2.5 rounded-full bg-white/[0.04] hover:bg-white/[0.09] text-[11px] font-medium text-emerald-300 border border-white/[0.08] transition"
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

      {/* Upload & AI Controls */}
      <div className="p-3.5 border-b border-white/[0.06] space-y-2.5">
        <div className="grid grid-cols-2 gap-1.5">
          <button
            disabled={!activeReplicate}
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-xl bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-xs font-medium text-zinc-100 border border-white/[0.08] transition"
          >
            <ImagePlus className="w-3.5 h-3.5 text-emerald-400" />
            Images
          </button>
          <button
            disabled={!activeReplicate}
            onClick={() => folderInputRef.current?.click()}
            className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-xl bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-40 text-xs font-medium text-zinc-100 border border-white/[0.08] transition"
          >
            <FolderUp className="w-3.5 h-3.5 text-amber-400" />
            Folder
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

        {/* Engine Toggles + Analyze Buttons */}
        <div className="space-y-1.5">
          <label
            className="flex items-center justify-between text-[11px] text-zinc-300 px-1 cursor-pointer"
            title="Run the lightweight ~1.2 MB RBC detector directly on YOUR laptop's GPU (WebGPU/WebGL) inside the browser!"
          >
            <span className="flex items-center gap-1.5 truncate">
              <span>Use My Device GPU</span>
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300">
                {browserGpuLabel}
              </span>
            </span>
            <input
              type="checkbox"
              checked={useBrowserGpu}
              onChange={(e) => onToggleBrowserGpu(e.target.checked)}
              className="accent-cyan-500 shrink-0"
            />
          </label>
          <label className="flex items-center justify-between text-[11px] text-zinc-400 px-1 cursor-pointer">
            <span>Server Cellpose AI</span>
            <input
              type="checkbox"
              checked={useCellpose}
              onChange={(e) => onToggleCellpose(e.target.checked)}
              className="accent-cyan-500 shrink-0"
            />
          </label>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <button
            disabled={!fields.some((f) => f.id === activeFieldId) || analyzing}
            onClick={onAnalyzeCurrent}
            className="flex items-center justify-center gap-1 py-1.5 px-2.5 rounded-full bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-xs font-semibold text-white shadow-md shadow-emerald-500/20 transition-all active:scale-95"
          >
            <Play className="w-3 h-3" />
            Analyze
          </button>
          <button
            disabled={!fields.length || analyzing}
            onClick={onAnalyzeAll}
            className="flex items-center justify-center gap-1 py-1.5 px-2.5 rounded-full bg-indigo-500 hover:bg-indigo-400 disabled:opacity-40 text-xs font-semibold text-white shadow-md shadow-indigo-500/20 transition-all active:scale-95"
          >
            <Zap className="w-3 h-3" />
            All Fields
          </button>
        </div>

        <button
          disabled={!activeReplicate || fields.length === 0 || scanningDuplicates}
          onClick={onScanDuplicates}
          className="w-full flex items-center justify-center gap-1.5 py-1.5 px-3 rounded-full bg-white/[0.04] hover:bg-amber-500/15 disabled:opacity-40 text-[11px] font-medium text-amber-200 border border-white/[0.08] hover:border-amber-400/40 transition"
          title="Scan for exact duplicates, near-duplicates, or repositioned/overlapping captures of the same microscope spot"
        >
          <ScanSearch className="w-3.5 h-3.5 text-amber-400" />
          {scanningDuplicates ? "Scanning Specimens..." : "Check Duplicates / Overlaps"}
        </button>

        {batchProgress && (
          <div className="text-[11px] text-cyan-200 bg-cyan-500/15 border border-cyan-400/30 rounded-xl px-3 py-1.5 animate-pulse">
            {batchProgress}
          </div>
        )}
      </div>

      {/* Field Micro-Cards */}
      <div className="flex-1 overflow-y-auto p-3 space-y-1.5">
        <div className="px-1 pb-1 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
          Fields ({fields.length})
        </div>
        {fields.length === 0 && (
          <div className="text-xs text-zinc-500 px-3 py-8 text-center rounded-2xl bg-white/[0.02] border border-dashed border-white/[0.08]">
            Upload microscope images or a folder to begin.
          </div>
        )}
        {fields.map((f) => (
          <div
            key={f.id}
            onClick={() => editingFieldId !== f.id && onSelectField(f.id)}
            onDoubleClick={() => {
              setEditingFieldId(f.id);
              setEditingFieldText(f.name);
            }}
            className={`group flex items-center justify-between gap-1 px-3 py-2 rounded-xl cursor-pointer transition-all ${
              activeFieldId === f.id
                ? "bg-white/[0.09] ring-1 ring-cyan-400/50 text-white shadow-sm"
                : "bg-white/[0.02] hover:bg-white/[0.06] text-zinc-300"
            }`}
          >
            <div className="min-w-0 flex-1">
              {editingFieldId === f.id ? (
                <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                  <input
                    autoFocus
                    value={editingFieldText}
                    onChange={(e) => setEditingFieldText(e.target.value)}
                    onBlur={() => commitFieldRename(f.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") commitFieldRename(f.id);
                      if (e.key === "Escape") setEditingFieldId(null);
                    }}
                    className="flex-1 min-w-0 bg-black/40 border border-cyan-400/60 rounded-lg px-2 py-0.5 text-xs text-white focus:outline-none"
                  />
                  <button
                    onMouseDown={(e) => {
                      e.preventDefault();
                      commitFieldRename(f.id);
                    }}
                    className="p-1 rounded-full bg-cyan-500/25 text-cyan-200 hover:bg-cyan-500/40"
                    title="Save name"
                  >
                    <Check className="w-3 h-3" />
                  </button>
                </div>
              ) : (
                <div className="text-xs font-semibold truncate" title="Double-click or click pencil to rename">
                  {f.name}
                </div>
              )}
              <div className="flex items-center gap-1.5 mt-1">
                <span className="text-[10px] font-mono text-zinc-500">
                  {f.grid_rows}×{f.grid_cols}
                </span>
                {f.status === "analyzed" || f.total_rbcs > 0 ? (
                  <span className="text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300">
                    {f.total_rbcs} RBCs
                  </span>
                ) : (
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-white/[0.05] text-zinc-500">
                    Pending
                  </span>
                )}
              </div>
            </div>
            {editingFieldId !== f.id && (
              <div className="flex items-center gap-0.5 shrink-0">
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    setEditingFieldId(f.id);
                    setEditingFieldText(f.name);
                  }}
                  className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-cyan-300 p-1.5 rounded-full hover:bg-cyan-500/10 transition"
                  title="Rename Field"
                >
                  <Pencil className="w-3.5 h-3.5" />
                </button>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteField(f.id);
                  }}
                  className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-red-400 p-1.5 rounded-full hover:bg-red-500/10 transition"
                  title="Delete Field"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
          </div>
        ))}
      </div>
    </aside>
  );
};
