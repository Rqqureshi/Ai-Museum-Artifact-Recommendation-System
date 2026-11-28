import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "./api.js";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(undefined); // undefined = still checking
  const [stats, setStats] = useState({ count: null, with_photo: null }); // live collection size
  const [modal, setModal] = useState(null); // null or { reason }
  const [profile, setProfile] = useState({ display_name: null, has_display_name: false });
  const [nameModal, setNameModal] = useState(false);

  const refresh = useCallback(() => api.me()
    .then((d) => { setUser(d.user); setStats({ count: d.count, with_photo: d.with_photo });
      setProfile({ display_name: d.display_name, has_display_name: d.has_display_name }); })
    .catch(() => setUser(null)), []);
  useEffect(() => { refresh(); }, [refresh]);

  const value = {
    user,
    stats,
    refresh,
    profile,
    login: async (name, pw) => { await api.login(name, pw); await refresh(); setModal(null); },
    signup: async (name, pw, display) => { await api.signup(name, pw, display); await refresh(); setModal(null); },
    saveDisplayName: async (name) => { const d = await api.profile(name); setProfile({ display_name: d.display_name, has_display_name: true }); },
    nameModal,
    editName: () => setNameModal(true),
    closeName: () => setNameModal(false),
    logout: async () => { await api.logout(); setUser(null); },
    requireLogin: (reason) => setModal({ reason }),
    modal,
    closeModal: () => setModal(null),
  };
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export const useAuth = () => useContext(AuthContext);

// "20,001" while the live number is known, otherwise a neutral fallback
export const useCount = () => {
  const { stats } = useAuth();
  return stats.count ? stats.count.toLocaleString("en-US") : "20,000+";
};
