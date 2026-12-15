import {unpack,score,totals} from './dist/score.mjs'
import fs from 'node:fs'
import z from 'node:zlib'
const read=zfile=>z.gunzipSync(fs.readFileSync('browser/dist/'+zfile+'.dat'))
const bookings=JSON.parse(read('samples'))
const [keys,...rows]=fs.readFileSync('results/test_predictions.csv','utf8').trim().split('\n').map(s=>s.split(','))
const data=bookings.data.map(a=>totals(Object.fromEntries(bookings.columns.map((k,i)=>[k,a[i]]))))
for (const name of ['Random Forest','Decision Tree','SVM','Gaussian NB','XGBoost']){
 const a=read(name.replaceAll(' ','_'))
 const p=unpack(a.buffer.slice(a.byteOffset,a.byteOffset+a.length))
 const col=keys.indexOf(name+'_score')
 let max=0,wrong=0,n=0
 rows.forEach((row,i)=>{
  const s=score(p,data[i])
  const error=Math.abs(s-Number(row[col]))
  max=Math.max(max,error)
  if(error>1e-5)n++
  if (Number(s>(name==='SVM'?0:.5))!==+row[col-1])wrong++
 })
 console.log(name,rows.length,'max score difference',max,'errors >1e-5',n,'wrong class',wrong)
 if(wrong||!(max<1e-5))process.exitCode=1
}
