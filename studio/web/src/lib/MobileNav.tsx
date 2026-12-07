import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import { useLocation } from 'react-router-dom'

const MOBILE_QUERY = '(max-width: 899px)'

function mediaMatches(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false
  }
  return window.matchMedia(MOBILE_QUERY).matches
}

/** True while the viewport is phone-width (portrait or landscape). Sidebar
 *  becomes an off-canvas drawer below this breakpoint. */
export function useIsMobile(): boolean {
  const [isMobile, setIsMobile] = useState(mediaMatches)

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return
    }
    const mql = window.matchMedia(MOBILE_QUERY)
    const onChange = () => setIsMobile(mql.matches)
    onChange()
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', onChange)
      return () => mql.removeEventListener('change', onChange)
    }
    // Safari < 14 / old Chromium.
    mql.addListener(onChange)
    return () => mql.removeListener(onChange)
  }, [])

  return isMobile
}

interface MobileNavValue {
  isOpen: boolean
  open: () => void
  close: () => void
  toggle: () => void
}

const NOOP: MobileNavValue = {
  isOpen: false,
  open: () => {},
  close: () => {},
  toggle: () => {},
}

const MobileNavContext = createContext<MobileNavValue>(NOOP)

/** Keeps the mobile drawer state above both Topbar (trigger) and Sidebar
 *  (panel). Tests may render either component standalone; the default context
 *  is a harmless no-op. */
export function MobileNavProvider({ children }: { children: ReactNode }) {
  const [isOpen, setIsOpen] = useState(false)
  const isMobile = useIsMobile()
  const { pathname } = useLocation()

  // A route change means the user picked a destination; close the drawer even
  // when the tapped link points at the current page.
  useEffect(() => {
    setIsOpen(false)
  }, [pathname])

  // Leaving phone width restores the desktop rail; the drawer must not linger.
  useEffect(() => {
    if (!isMobile) setIsOpen(false)
  }, [isMobile])

  useEffect(() => {
    if (!isOpen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setIsOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isOpen])

  const value = useMemo<MobileNavValue>(() => ({
    isOpen,
    open: () => setIsOpen(true),
    close: () => setIsOpen(false),
    toggle: () => setIsOpen((prev) => !prev),
  }), [isOpen])

  return (
    <MobileNavContext.Provider value={value}>
      {children}
    </MobileNavContext.Provider>
  )
}

export function useMobileNav(): MobileNavValue {
  return useContext(MobileNavContext)
}
