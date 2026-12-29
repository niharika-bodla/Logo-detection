import { createContext, useContext } from "react";
import type { Health, Metadata } from "./api";

export type AppStatus = { health?: Health; metadata?: Metadata; offline: boolean; reload: () => void };
export const StatusContext = createContext<AppStatus>({ offline: false, reload: () => {} });
export const useAppStatus = () => useContext(StatusContext);
