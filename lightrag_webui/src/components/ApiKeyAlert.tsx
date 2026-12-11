import { useState, useCallback, useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import {
  AlertDialog,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogHeader,
  AlertDialogTitle
} from '@/components/ui/AlertDialog'
import Button from '@/components/ui/Button'
import Input from '@/components/ui/Input'
import { useSettingsStore } from '@/stores/settings'
import { useBackendState } from '@/stores/state'
import { InvalidApiKeyError, RequireApiKeError, listKnowledgeBases } from '@/api/lightrag'

interface ApiKeyAlertProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

const ApiKeyAlert = ({ open: opened, onOpenChange: setOpened }: ApiKeyAlertProps) => {
  const { t } = useTranslation()
  const apiKey = useSettingsStore.use.apiKey()
  const [tempApiKey, setTempApiKey] = useState<string>('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const message = useBackendState.use.message()

  // Mirror the stored key into the editable field when it changes or the dialog
  // opens. Adjusted during render rather than in an effect: an effect would
  // render the stale key first and then correct it, costing an extra render and
  // briefly showing the previous value.
  //
  // The verification below writes the candidate into the store itself, so this
  // only reacts to the key the dialog *opened* with: matching on `apiKey` would
  // clobber the field and the error on every rejected attempt.
  const [openedWith, setOpenedWith] = useState({ apiKey, opened })
  if (openedWith.opened !== opened) {
    setOpenedWith({ apiKey, opened })
    setTempApiKey(apiKey || '')
    setError(null)
  } else if (!opened && openedWith.apiKey !== apiKey) {
    setOpenedWith({ apiKey, opened })
  }

  // Open the dialog when the backend reports a credential problem. This stays
  // an effect: it reacts to an external store value and calls the parent's
  // setter, which must not happen during render.
  useEffect(() => {
    if (message) {
      if (message.includes(InvalidApiKeyError) || message.includes(RequireApiKeError)) {
        setOpened(true)
      }
    }
  }, [message, setOpened])

  // Saving used to close the dialog unconditionally, so a wrong key looked
  // accepted and the next request failed exactly as before. The candidate is
  // now proven against a protected endpoint before the dialog closes.
  const inFlightRef = useRef(false)
  const saveApiKey = useCallback(async () => {
    // Enter in the input and a click on Save can land in the same tick, before
    // `saving` has re-rendered: a ref is the only guard that sees both.
    if (inFlightRef.current) {
      return
    }
    const candidate = tempApiKey.trim()
    if (!candidate) {
      setError(t('apiKeyAlert.invalid'))
      return
    }
    const previousKey = useSettingsStore.getState().apiKey
    inFlightRef.current = true
    setSaving(true)
    setError(null)
    useSettingsStore.getState().setApiKey(candidate)
    try {
      await listKnowledgeBases()
      // The fresh key works, so the refusal that opened this dialog no longer
      // describes reality.
      useBackendState.getState().clear()
      setOpened(false)
    } catch {
      useSettingsStore.getState().setApiKey(previousKey)
      setError(t('apiKeyAlert.invalid'))
    } finally {
      inFlightRef.current = false
      setSaving(false)
    }
  }, [tempApiKey, setOpened, t])

  const handleTempApiKeyChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      setTempApiKey(e.target.value)
      setError(null)
    },
    [setTempApiKey]
  )

  return (
    <AlertDialog open={opened} onOpenChange={setOpened}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t('apiKeyAlert.title')}</AlertDialogTitle>
          <AlertDialogDescription>
            {t('apiKeyAlert.description')}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <div className="flex flex-col gap-4">
          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault()
              void saveApiKey()
            }}
          >
            <Input
              type="password"
              value={tempApiKey}
              onChange={handleTempApiKeyChange}
              placeholder={t('apiKeyAlert.placeholder')}
              className="max-h-full w-full min-w-0"
              autoComplete="off"
            />

            <Button
              type="submit"
              variant="outline"
              size="sm"
              disabled={saving}
            >
              {saving ? t('common.saving') : t('apiKeyAlert.save')}
            </Button>
          </form>
          {error && <div className="text-sm text-red-500">{error}</div>}
          {message && !error && (
            <div className="text-sm text-red-500">{message}</div>
          )}
        </div>
      </AlertDialogContent>
    </AlertDialog>
  )
}

export default ApiKeyAlert
