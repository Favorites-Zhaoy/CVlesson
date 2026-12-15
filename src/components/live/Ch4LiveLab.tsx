import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { MobileSamLab } from './MobileSamLab'

export function Ch4LiveLab({ backend, onRecheckBackend }: BackendProps) {
  const available = backend.status === 'online' && backend.capabilities?.ch4_mobilesam === true
  const offline = '可以先看看默认猫照的抠图成片。连接本机后端后，就能上传自己的照片，点选主体并换底。'

  return (
    <div className="space-y-5">
      <LiveStatusBanner
        backend={backend}
        onRecheckBackend={onRecheckBackend}
        offline={offline}
        online={available
          ? '已连接本机 MobileSAM。首次编码通常约半秒，同一张图的后续点选会复用图像特征，解码约几十毫秒。'
          : '当前后端还没有启用 MobileSAM。可以先看默认猫照的成片，重启后端后再点「重新检测」。'}
      />
      <MobileSamLab available={available} />
    </div>
  )
}
