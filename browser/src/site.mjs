import {unpack,totals,score} from '/score.mjs'
const q=s=>document.querySelector(s)
const all=s=>Array.from(document.querySelectorAll(s))
const query=new URLSearchParams(location.search)
const sample=Math.max(1,Math.min(35763,parseInt(query.get('sample'),10)||1))
const groups={all:'All hotels',city:'City Hotel',resort:'Resort Hotel'}
const models=['Decision Tree','Gaussian NB','Random Forest','SVM','XGBoost']
const name=models.includes(query.get('model'))?query.get('model'):'Random Forest'
const data=Object.hasOwn(groups,query.get('data'))?query.get('data'):'all'
const url=(model,source='saved',sample=1)=>'/prediction.html?'+new URLSearchParams({sample,model,source})
async function read(file){
  const r=await fetch('/'+file+'.dat')
  if(!r.ok)throw Error('Download failed')
  const b=await r.arrayBuffer()
  if(new Uint8Array(b)[0]!==31)return b
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
const cache=new Map()
async function load(model){
  if(!cache.has(model))cache.set(model,unpack(await read(model.replaceAll(' ','_'))))
  return cache.get(model)
}
function storage(action,key,value){
  return new Promise((resolve,reject)=>{
    const db=indexedDB.open('hotel-models-v1',1)
    db.onupgradeneeded=()=>db.result.createObjectStore('fits')
    db.onerror=()=>reject(db.error)
    db.onsuccess=()=>{
      const tx=db.result.transaction('fits',action==='put'?'readwrite':'readonly')
      const store=tx.objectStore('fits')
      const op=action==='put'?store.put(value,key):action==='list'?store.getAllKeys():store.get(key)
      tx.oncomplete=()=>{db.result.close();resolve(op.result)}
      tx.onabort=()=>reject(tx.error)
    }
  })
}
async function booking(){
  const {data,columns}=JSON.parse(new TextDecoder().decode(await read('samples')))
  return totals(Object.fromEntries(columns.map((k,i)=>[k,data[sample-1][i]])))
}
async function home(){
  q('#sample').value=sample
  q('.picker').onsubmit=e=>{e.preventDefault();location.assign('/?sample='+q('#sample').value)}
  if(sample===1)return
  q('.hero').style.visibility='hidden'
  const row=await booking()
  q('[data-step="-1"]').disabled=sample===1
  q('[data-step="1"]').disabled=sample===35763
  const type=row.hotel==='City Hotel'?'city':'resort'
  q('#scene').src='/static/'+type+'-room.jpg'
  all('[data-view]').forEach((b,i)=>b.dataset.view=type+(i?'':'-room'))
  q('.hero figcaption').textContent='Illustrative '+type+' hotel photo. The original dataset identifies hotels by type only.'
  q('.context b').textContent=row.hotel
  q('.context span').textContent=[row.arrival_date_day_of_month,row.arrival_date_month,row.arrival_date_year].join(' ')
  const measures=[[row.lead_time,365,'day'],[row.total_nights,20,'night'],[row.total_guests,10,'guest']]
  all('.measurement').forEach((el,i)=>{
    const [v,max,unit]=measures[i]
    el.querySelector('strong').textContent=v==null?'Unknown':v+' '+unit+(v===1?'':'s')
    const b=el.querySelector('b')
    b.hidden=v==null
    b.style.left=Math.min(99.4,100*(v+0.5)/(max+1))+'%'
  })
  all('.summary a').forEach((a,i)=>a.href=url(name,'saved',sample)+(i?'#inputs':''))
  q('#details h2').textContent='Booking '+sample
  all('#details .detail strong').forEach((el,i)=>el.textContent=Object.values(row)[i]??'Unknown')
  q('.hero').style.visibility='visible'
}
function trainWorker(model,group,rows,status){
  return new Promise((resolve,reject)=>{
    const worker=new Worker('/worker.js')
    worker.onmessage=e=>{
      if(typeof e.data==='string'){status.textContent=e.data;return}
      worker.terminate()
      if(e.data.error)reject(Error('Training failed'))
      else resolve(e.data)
    }
    worker.onerror=()=>{worker.terminate();reject(Error('Worker error'))}
    worker.postMessage({name:model,group,rows},[rows])
  })
}
function training(){
  const classifier=q('#train-model'),scope=q('#train-scope'),msg=q('.notice'),status=q('#progress')
  classifier.value=name
  scope.value=data
  classifier.onchange=()=>{
    all('[data-parameters]').forEach(el=>el.hidden=el.dataset.parameters!==classifier.value)
    msg.hidden=true
  }
  classifier.onchange()
  scope.onchange=()=>msg.hidden=true
  q('#train').onsubmit=async e=>{
    e.preventDefault()
    const fit=e.submitter.value==='train'
    const model=classifier.value,scopeKey=scope.value
    all('#train button,#train select').forEach(b=>b.disabled=true)
    status.hidden=false
    msg.hidden=true
    status.textContent=fit?'Reading training bookings…':'Loading the saved pipeline…'
    try{
      if(fit){
        const result=await trainWorker(model,scopeKey,await read('train'),status)
        await storage('put',model+'|'+scopeKey,result)
      }else await load(model)
      msg.textContent=fit?model+' trained on '+scope.selectedOptions[0].textContent+'.':model+' loaded from the saved study. It used all 83,447 training bookings.'
      const link=document.createElement('a')
      link.className='plain-link'
      link.href=url(model,fit?scopeKey:'saved')
      link.textContent='Open prediction'
      msg.append(link)
    }catch(err){
      console.error(err)
      msg.textContent=fit?'Training could not finish. Check the connection and device storage, or load the saved model.':'The download failed. Please try again.'
    }finally{
      status.hidden=true
      msg.hidden=false
      all('#train button,#train select').forEach(b=>b.disabled=false)
    }
  }
}
async function prediction(){
  const form=q('#predict'),model=q('#predict-model'),source=q('#pipeline'),out=q('#outcome'),button=q('#run')
  const original=button.innerHTML
  model.value=name
  form.elements.sample.value=sample
  q('.page-title a').href='/?sample='+sample
  button.disabled=true
  if(sample!==1){
    const row=await booking()
    for (const [k,v] of Object.entries(row)){
      if(form.elements[k])form.elements[k].value=v??''
    }
  }
  let fits=[]
  try{fits=await storage('list')}catch{}
  function refresh(){
    source.length=1
    fits.filter(key=>key.startsWith(model.value+'|')).forEach(key=>{
      const group=key.split('|')[1]
      source.add(new Option('Retrained · '+groups[group],group))
    })
    q('.predict-panel .plain-link').href=url(model.value,'saved',sample)
    q('.predict-panel .plain-link').textContent='Reset to booking '+sample
  }
  model.onchange=refresh
  refresh()
  out.textContent='Booking '+sample+' is ready. Run the model to see the predicted class.'
  if(query.get('source')&&query.get('source')!=='saved'){
    if(fits.includes(model.value+'|'+query.get('source')))source.value=query.get('source')
    else out.textContent='This device does not have that refit. The saved study model is selected.'
  }
  button.disabled=false
  let revision=0
  form.oninput=()=>{revision++;out.textContent='Booking or model changed. Run the prediction to update the result.'}
  form.onsubmit=async e=>{
    e.preventDefault()
    const row=totals(Object.fromEntries(new FormData(form)))
    const m=['January','February','March','April','May','June','July','August','September','October','November','December'].indexOf(row.arrival_date_month)
    if(new Date(+row.arrival_date_year,m,+row.arrival_date_day_of_month).getMonth()!==m){
      out.textContent='Select a valid calendar date.';return
    }
    if(!(row.total_guests>0||+row.adults+(+row.babies)>0)){out.textContent='A booking needs at least one guest.';return}
    const version=revision
    button.disabled=true
    button.textContent='Predicting…'
    out.textContent='Reading the fitted model…'
    try{
      const p=row.source==='saved'?await load(row.model):unpack(await storage('get',row.model+'|'+row.source))
      if(version!==revision)return
      const value=score(p,row),svm=row.model==='SVM'
      const label=value>(svm?0:0.5)?'Canceled':'Kept'
      const detail=svm?'Decision score '+value.toFixed(3)+'. A positive value favors cancellation.':'Cancellation score '+(value*100).toFixed(1)+'%. This estimate can be wrong.'
      const bar=svm?'':'<div class="bar"><i style="width:'+100*value+'%"></i></div>'
      out.innerHTML='<div class="output"><span>'+row.model+' predicts</span><strong>'+label+'</strong>'+bar+'<p>'+detail+'</p></div>'
      out.scrollIntoView({block:'nearest'})
    }catch{out.textContent='Could not load this model. Check your connection or try the saved study model.'}
    finally{button.disabled=false;button.innerHTML=original}
  }
}
if(q('[data-submit]'))q('[data-submit]').onchange=e=>location.assign('/evaluation-'+e.target.value.toLowerCase().replaceAll(' ','-')+'.html')
if(q('#train'))training()
if(q('#sample')||q('#predict')){
  const ready=q('#sample')?home():prediction()
  ready.catch(()=>{q('.page-title p').textContent='The selected booking could not be loaded. Refresh to try again.'})
}
