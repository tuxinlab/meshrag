import { cn } from '@/lib/utils'
import { useBackendState } from '@/stores/state'
import { useState } from 'react'
import StatusDialog from './StatusDialog'
import { useTranslation } from 'react-i18next'

const StatusIndicator = () => {
  const { t } = useTranslation()
  const health = useBackendState.use.health()
  const lastCheckTime = useBackendState.use.lastCheckTime()
  const status = useBackendState.use.status()
  const [dialogOpen, setDialogOpen] = useState(false)

  // The pulse is a CSS animation keyed on the last health check. Previously an
  // effect flipped a boolean to true and set a 300ms timer to flip it back,
  // which forced an extra render on every check just to drive an animation the
  // browser can run on its own. Changing the key restarts the animation.
  const pulseKey = lastCheckTime ?? 0

  return (
    <div className="fixed right-4 bottom-4 flex items-center gap-2 opacity-80 select-none">
      <div
        className="flex cursor-pointer items-center gap-2"
        onClick={() => setDialogOpen(true)}
      >
        <div
          key={pulseKey}
          className={cn(
            'h-3 w-3 rounded-full transition-all duration-300',
            'shadow-[0_0_8px_rgba(0,0,0,0.2)]',
            health ? 'bg-green-500' : 'bg-red-500',
            'animate-status-pulse',
            health && 'shadow-[0_0_12px_rgba(34,197,94,0.4)]',
            !health && 'shadow-[0_0_12px_rgba(239,68,68,0.4)]'
          )}
        />
        <span className="text-muted-foreground text-xs">
          {health ? t('graphPanel.statusIndicator.connected') : t('graphPanel.statusIndicator.disconnected')}
        </span>
      </div>

      <StatusDialog
        open={dialogOpen}
        onOpenChange={setDialogOpen}
        status={status}
      />
    </div>
  )
}

export default StatusIndicator
