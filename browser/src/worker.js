const cdn='https://cdn.jsdelivr.net/pyodide/v0.29.3/full/'
self.onmessage=async ({data})=>{
  try{
    self.postMessage('Loading Python packages for training…')
    importScripts(cdn+'pyodide.js')
    const py=await loadPyodide({indexURL:cdn})
    await py.loadPackage(data.name==='XGBoost'?['scikit-learn','xgboost']:['scikit-learn'])
    const [schema,packing,refit]=await Promise.all(['schema.json','packing.py','refit.py'].map(async url=>(await fetch(url)).text()))
    py.globals.set('schema_json',schema)
    py.globals.set('classifier',data.name)
    py.globals.set('group',data.group)
    py.FS.writeFile('/training',new Uint8Array(data.rows))
    self.postMessage('Fitting '+data.name+' on this device. Keep this tab open.')
    await py.runPythonAsync(packing+'\n'+refit)
    const bytes=py.FS.readFile('/pipeline')
    self.postMessage(bytes.buffer,[bytes.buffer])
  }catch(e){console.error(e);self.postMessage({error:true})}
}
