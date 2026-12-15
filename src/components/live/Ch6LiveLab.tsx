import { ClassAttendance } from './ClassAttendance'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'

export function Ch6LiveLab(props: BackendProps) {
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="班级照片与名册仅保存在本机以保护同学隐私，启动本机后端后即可使用合照点名与名册管理；未连后端时可在第 2、3 栏查看公开人脸实验图。"
      online="后端已连接：可直接用班级活动合照、上传照片或摄像头抓拍完成整班点名，并支持名册维护与导出考勤表。" />
    <ClassAttendance {...props} />
  </div>
}
