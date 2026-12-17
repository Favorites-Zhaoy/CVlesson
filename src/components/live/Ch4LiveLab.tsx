import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { MobileSamLab } from './MobileSamLab'

export function Ch4LiveLab({ backend, onRecheckBackend }: BackendProps) {
  const available = backend.status === 'online' && backend.capabilities?.ch4_mobilesam === true
  const offline = '离线可对照样例原图、主体掩码与换底结果。连接本地推理服务后，可上传图像并用点或框指定分割区域。'

  return (
    <div className="space-y-5">
      <LiveStatusBanner
        backend={backend}
        onRecheckBackend={onRecheckBackend}
        offline={offline}
        online={available
          ? 'MobileSAM 对每张图像先提取特征，后续点选复用该特征并重新解码掩码。'
          : '当前服务未提供 MobileSAM 推理，可继续查看离线样例的分割与换底结果。'}
      />
      <MobileSamLab available={available} />
    </div>
  )
}
