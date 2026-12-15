export function unpack(buffer){
  const data = new DataView(buffer)
  const length = data.getUint32(0,true)
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,length)))
  return {...header,nodes:new DataView(buffer,4+length)}
}
export function score(p,row){
  const x=p.numeric.map((key,j)=>{
    const n=row[key]==null||row[key]==='' ? p.medians[j] : Number(row[key])
    return p.scale ? (n-p.mean[j])/p.scale[j] : n
  })
  for (const [key,values] of Object.entries(p.cats)) {
    for (const val of values) x.push(Number(row[key]===val))
  }
  if (p.model==='Gaussian NB'){
    const log=p.prior.map((prior,k)=>x.reduce((sum,t,j)=>{
      const v=p.var[k][j]
      return sum-0.5*(Math.log(2*Math.PI*v)+(t-p.theta[k][j])**2/v)
    },Math.log(prior)))
    return 1/(1+Math.exp(log[0]-log[1]))
  }
  if (p.model==='SVM') return x.reduce((sum,t,j)=>sum+p.weights[j]*t,p.bias)
  const f=Math.fround
  if (p.model==='XGBoost'){
    let value=f(p.bias)
    for (const [l,r,feature,t] of p.trees) {
      let i=0
      while(l[i]!==-1) i=f(x[feature[i]])<f(t[i])?l[i]:r[i]
      value=f(value+f(t[i]))
    }
    return f(1/f(1+f(Math.exp(-value))))
  }
  let sum=0
  for (const root of p.roots){
    const base=root*11
    let i=base
    while (true){
      const field=p.nodes.getUint8(i)
      const v=p.nodes.getFloat64(i+3,true)
      if(field===255){sum+=v;break}
      i=f(x[field])<=v ? i+11 : base+11*p.nodes.getUint16(i+1,true)
    }
  }
  return sum/p.roots.length
}
export function totals(row){
  const guests=row.children===''||row.children==null ? null : +row.children+(+row.adults)+(+row.babies)
  const nights=+row.stays_in_week_nights+(+row.stays_in_weekend_nights)
  return {...row,total_guests:guests,total_nights:nights}
}
