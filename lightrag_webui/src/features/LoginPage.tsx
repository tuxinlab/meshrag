import { useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuthStore, useBackendState } from '@/stores/state'
import { useSettingsStore } from '@/stores/settings'
import { loginToServer, getAuthStatus, listKnowledgeBases } from '@/api/lightrag'
import { canAutoGuestLogin } from '@/lib/utils'
import { toast } from 'sonner'
import { useTranslation } from 'react-i18next'
import { Card, CardContent, CardHeader } from '@/components/ui/Card'
import Input from '@/components/ui/Input'
import Button from '@/components/ui/Button'

import AppSettings from '@/components/AppSettings'

const LoginPage = () => {
  const navigate = useNavigate()
  const { login, isAuthenticated } = useAuthStore()
  const storedApiKey = useSettingsStore.use.apiKey()
  const { t } = useTranslation()
  const [loading, setLoading] = useState(false)
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [apiKey, setApiKey] = useState(storedApiKey || '')
  // API-key-only deployments have no accounts to log into: the guest token
  // the server hands out must be paired with the key the user enters here.
  const [needsApiKey, setNeedsApiKey] = useState(false)
  const [checkingAuth, setCheckingAuth] = useState(true)
  const authCheckRef = useRef(false); // Prevent duplicate calls in Vite dev mode

  useEffect(() => {
    console.log('LoginPage mounted')
  }, []);

  // Check if authentication is configured, skip login if not
  useEffect(() => {

    const checkAuthConfig = async () => {
      // Prevent duplicate calls in Vite dev mode
      if (authCheckRef.current) {
        return;
      }
      authCheckRef.current = true;

      try {
        // If already authenticated, redirect to home
        if (isAuthenticated) {
          navigate('/')
          return
        }

        // Check auth status
        const status = await getAuthStatus()

        // Set session flag for version check to avoid duplicate checks in App component
        if (status.core_version || status.api_version) {
          sessionStorage.setItem('VERSION_CHECKED_FROM_LOGIN', 'true');
        }

        if (canAutoGuestLogin(status)) {
          // If auth is not configured, use the guest token and redirect
          login(status.access_token, true, status.core_version, status.api_version, status.webui_title || null, status.webui_description || null)
          if (status.message) {
            toast.info(status.message)
          }
          navigate('/')
          return
        }

        // An API key is required on top of the guest token: show a key form
        // instead of signing in as a guest that every request will reject.
        if (!status.auth_configured && status.api_key_required) {
          setNeedsApiKey(true)
        }

        // Only set checkingAuth to false if we need to show the login page
        setCheckingAuth(false);

      } catch (error) {
        console.error('Failed to check auth configuration:', error)
        // Also set checkingAuth to false in case of error
        setCheckingAuth(false);
      }
      // Removed finally block as we're setting checkingAuth earlier
    }

    // Execute immediately
    checkAuthConfig()

    // Cleanup function to prevent state updates after unmount
    return () => {
    }
  }, [isAuthenticated, login, navigate])

  // Don't render anything while checking auth
  if (checkingAuth) {
    return null
  }

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    if (needsApiKey) {
      // No accounts exist: take the guest token and pair it with the key.
      if (!apiKey.trim()) {
        toast.error(t('apiKeyAlert.description'))
        return
      }
      const previousKey = useSettingsStore.getState().apiKey
      try {
        setLoading(true)
        useSettingsStore.getState().setApiKey(apiKey.trim())
        // A guest token left over from an earlier session would ride along on
        // the probe below; the backend validates the token first, so a stale
        // one answers 401 and the key never gets checked. The probe needs a
        // clean slate, and the fresh guest token is fetched afterwards.
        localStorage.removeItem('LIGHTRAG-API-TOKEN')
        // /health is on the auth whitelist, so it answers 200 for any key and
        // cannot prove anything. /knowledge_bases is protected: a wrong key is
        // a 403 there, which is the cheapest honest probe available.
        await listKnowledgeBases()
        const status = await getAuthStatus()
        const token = status.access_token
        if (!token) {
          throw new Error('No guest token returned')
        }
        login(token, true, status.core_version, status.api_version,
          status.webui_title || null, status.webui_description || null)
        // A refused probe while the user was typing left an "API Key required"
        // message in the shared store; clear it, or App opens the key dialog
        // again the moment it mounts.
        useBackendState.getState().clear()
        sessionStorage.setItem('VERSION_CHECKED_FROM_LOGIN', 'true')
        toast.success(t('login.successMessage'))
        navigate('/')
      } catch (error) {
        console.error('API key login failed:', error)
        // Restore the previous key: a typo must not also erase a working one.
        useSettingsStore.getState().setApiKey(previousKey)
        setApiKey(previousKey || '')
        toast.error(t('apiKeyAlert.invalid'))
      } finally {
        setLoading(false)
      }
      return
    }

    if (!username || !password) {
      toast.error(t('login.errorEmptyFields'))
      return
    }

    try {
      setLoading(true)
      const response = await loginToServer(username, password)

      // Get previous username from localStorage
      const previousUsername = localStorage.getItem('LIGHTRAG-PREVIOUS-USER')

      // Check if it's the same user logging in again
      const isSameUser = previousUsername === username

      // If it's not the same user, clear chat history
      if (isSameUser) {
        console.log('Same user logging in, preserving chat history')
      } else {
        console.log('Different user logging in, clearing chat history')
        // Directly clear chat history instead of setting a flag
        useSettingsStore.getState().setRetrievalHistory([])
      }

      // Update previous username
      localStorage.setItem('LIGHTRAG-PREVIOUS-USER', username)

      // Check authentication mode
      const isGuestMode = response.auth_mode === 'disabled'
      login(response.access_token, isGuestMode, response.core_version, response.api_version, response.webui_title || null, response.webui_description || null)

      // Set session flag for version check
      if (response.core_version || response.api_version) {
        sessionStorage.setItem('VERSION_CHECKED_FROM_LOGIN', 'true');
      }

      if (isGuestMode) {
        // Show authentication disabled notification
        toast.info(response.message || t('login.authDisabled', 'Authentication is disabled. Using guest access.'))
      } else {
        toast.success(t('login.successMessage'))
      }

      // Navigate to home page after successful login
      navigate('/')
    } catch (error) {
      console.error('Login failed...', error)
      toast.error(t('login.errorInvalidCredentials'))

      // Clear any existing auth state
      useAuthStore.getState().logout()
      // Clear local storage
      localStorage.removeItem('LIGHTRAG-API-TOKEN')
    } finally {
      setLoading(false)
    }
  }

  return (
    // w-full, not w-screen: w-screen is always the viewport width, so on a phone
    // it overflows whatever contains the page and pushes the card sideways.
    // min-h-screen keeps the full-height gradient without pinning the width.
    <div className="flex min-h-screen w-full items-center justify-center bg-gradient-to-br from-emerald-50 to-teal-100 dark:from-gray-900 dark:to-gray-800">
      <div className="absolute top-4 right-4 flex items-center gap-2">
        <AppSettings className="bg-white/30 dark:bg-gray-800/30 backdrop-blur-sm rounded-md" />
      </div>
      <Card className="w-full max-w-[480px] shadow-lg mx-4">
        <CardHeader className="flex items-center justify-center space-y-2 pb-8 pt-6">
          <div className="flex flex-col items-center space-y-4">
            <img src="logo.png" alt="MeshRAG Logo" className="h-14 w-14" />
            <div className="text-center space-y-2">
              <h1 className="text-3xl font-bold tracking-tight">MeshRAG</h1>
              <p className="text-muted-foreground text-sm">
                {needsApiKey
                  ? t('apiKeyAlert.description')
                  : t('login.description')}
              </p>
            </div>
          </div>
        </CardHeader>
        <CardContent className="px-8 pb-8">
          <form onSubmit={handleSubmit} className="space-y-6">
            {needsApiKey ? (
              <div className="space-y-2">
                <label htmlFor="api-key-input" className="text-sm font-medium">
                  {t('apiKeyAlert.label')}
                </label>
                <Input
                  id="api-key-input"
                  type="password"
                  placeholder={t('apiKeyAlert.placeholder')}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  autoComplete="off"
                  className="h-11"
                />
              </div>
            ) : (
              <>
                <div className="flex items-center gap-4">
                  <label htmlFor="username-input" className="text-sm font-medium w-16 shrink-0">
                    {t('login.username')}
                  </label>
                  <Input
                    id="username-input"
                    placeholder={t('login.usernamePlaceholder')}
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    required
                    className="h-11 flex-1"
                  />
                </div>
                <div className="flex items-center gap-4">
                  <label htmlFor="password-input" className="text-sm font-medium w-16 shrink-0">
                    {t('login.password')}
                  </label>
                  <Input
                    id="password-input"
                    type="password"
                    placeholder={t('login.passwordPlaceholder')}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                    className="h-11 flex-1"
                  />
                </div>
              </>
            )}
            <Button
              type="submit"
              className="w-full h-11 text-base font-medium mt-2"
              disabled={loading}
            >
              {/* Both forms sign in; the key is the credential, not a setting
                  to save, so the label matches the account form. */}
              {loading ? t('login.loggingIn') : t('login.loginButton')}
            </Button>
          </form>
        </CardContent>
      </Card>
    </div>
  )
}

export default LoginPage
