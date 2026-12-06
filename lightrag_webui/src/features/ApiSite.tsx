import { useTranslation } from 'react-i18next'
import { backendBaseUrl } from '@/lib/constants'

export default function ApiSite() {
  const { t } = useTranslation()
  // The iframe used to be gated on a state flag that an effect flipped to true
  // on mount. That render round-trip changed nothing: the iframe always mounts,
  // so the flag is constant and the effect only cost a second render.
  const iframeLoaded = true

  // Use CSS to hide content when tab is not visible
  return (
    <div className="size-full">
      {iframeLoaded ? (
        <iframe
          src={backendBaseUrl + '/docs'}
          className="size-full w-full h-full"
          style={{ width: '100%', height: '100%', border: 'none' }}
          // Use key to ensure iframe doesn't reload
          key="api-docs-iframe"
        />
      ) : (
        <div className="flex h-full w-full items-center justify-center bg-background">
          <div className="text-center">
            <div className="mb-2 h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent"></div>
            <p>{t('apiSite.loading')}</p>
          </div>
        </div>
      )}
    </div>
  )
}
