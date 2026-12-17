import { ClassAttendance } from './ClassAttendance'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'

export function Ch6LiveLab(props: BackendProps) {
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="班级照片与名册保存在本机。公开人脸样例与五点对齐结果可在第 06 章的上机实验和改进栏目查看。"
      online="可选用活动合照、上传照片或摄像头抓拍进行点名，并维护名册、导出考勤记录。" />
    <ClassAttendance {...props} />
  </div>
}
