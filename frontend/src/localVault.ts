/**
 * Browser-side IndexedDB Persistent Vault for Project Imager.
 *
 * Automatically stores full replicate snapshots (.zip with seed.json + images + all cell labels)
 * in the labmate's browser so that even if Render Free Tier spins down and wipes its ephemeral
 * disk, refreshing or returning the next day seamlessly restores their exact saved progress!
 */

export interface VaultSnapshot {
  nameKey: string;
  replicateName: string;
  savedAt: string; // ISO timestamp
  serverBootId: string;
  fieldCount: number;
  totalCells: number;
  zipBlob: Blob;
}

const DB_NAME = "project_imager_vault_v1";
const STORE_NAME = "replicate_snapshots";
const DB_VERSION = 1;

function openVaultDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof window === "undefined" || !("indexedDB" in window)) {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = window.indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "nameKey" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB"));
  });
}

export function normalizeReplicateKey(name: string): string {
  return name.trim().toLowerCase();
}

export async function putVaultSnapshot(snapshot: VaultSnapshot): Promise<void> {
  const db = await openVaultDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(snapshot);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error || new Error("Failed to save snapshot to browser vault"));
    };
  });
}

export async function listVaultSnapshots(): Promise<VaultSnapshot[]> {
  try {
    const db = await openVaultDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        db.close();
        resolve((req.result as VaultSnapshot[]) || []);
      };
      req.onerror = () => {
        db.close();
        reject(req.error);
      };
    });
  } catch {
    return [];
  }
}

export async function deleteVaultSnapshot(replicateName: string): Promise<void> {
  try {
    const db = await openVaultDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(normalizeReplicateKey(replicateName));
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  } catch {
    // Ignore storage errors
  }
}

export async function updateVaultBootId(nameKey: string, serverBootId: string): Promise<void> {
  try {
    const db = await openVaultDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const getReq = store.get(nameKey);
      getReq.onsuccess = () => {
        const rec = getReq.result as VaultSnapshot | undefined;
        if (rec) {
          rec.serverBootId = serverBootId;
          store.put(rec);
        }
      };
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  } catch {
    // Ignore
  }
}
