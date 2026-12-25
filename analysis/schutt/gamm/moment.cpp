// Gaussian additive mixed regression with training-only moment estimates.
// Every input column is indexed by a design value, never by a held-out response.
#include <Eigen/Dense>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <cmath>
#include <vector>
#include <algorithm>

using namespace Eigen;
using M = MatrixXd;
using V = VectorXd;
using CM = Map<const M>;
using CV = Map<const V>;

static M product(const M &a, const M &b) {
    M z(a.rows(),b.cols());
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,a.rows(),b.cols(),a.cols(),
        1,a.data(),a.rows(),b.data(),b.rows(),0,z.data(),z.rows());
    return z;
}

// Return population coefficients and variance components. Entries in F and Z
// index fixed basis columns and random slope columns, each starting with 0.
// Rows with identical design within a list are compressed using multiplicity.
// Orthogonal within-list contrasts contribute to traces and response moments.
extern "C" int train(int n, int r, int s, int h, int nx, int nz, int models,
 const double *px, const double *pz, const double *pmask, const int *sid,
 const double *pr, const double *ps, const double *py, const double *pyy,
 const double *pry, const double *pnorm, const int *F,const int *Z,
 double *out, double *vout) {
    CM X(px,n,nx), A(pz,n,nz), B(pmask,r,n), Y(py,n,h);
    CV rw(pr,r),sw(ps,s), yy(pyy,h);
    CM ry(pry,r*nz,h),rnorm(pnorm,nz,h);
    int m = r+s;
    V mult(m); mult << rw,sw;
    V root = mult.cwiseSqrt();
    V nr=B.transpose()*rw, ns(n);
    for (int i=0;i<n;i++) ns(i)=sw(sid[i]);
    V weight = nr.cwiseProduct(ns);
    const double N=weight.sum();
    M xty=X.transpose()*Y;
    M gram = product(X.transpose(), weight.asDiagonal()*X);
    // By-sentence sums of the response by predictor, and cross-products
    // of each random column and every fixed basis column.
    M sy = M::Zero(s*nz,h);
    for(int i=0;i<n;i++) sy.middleRows(sid[i]*nz,nz).noalias() += A.row(i).transpose()*Y.row(i);
    for (int model=0;model<models;model++) {
        const int *f=F+model*nx, *z=Z+model*nz;
        int p=0,k=0;
        while (p<nx && f[p]>=0) ++p;
        while (k<nz && z[k]>=0) ++k;
        if (k>3 || p==0 || k==0) return 1;
        int d=m*k;
        M g(p,p), c(p,h), w(n,p);
        for(int j=0;j<p;j++) {
            c.row(j)=xty.row(f[j]);
            w.col(j)=X.col(f[j]);
            for (int i=0;i<p;i++) g(i,j)=gram(f[i],f[j]);
        }
        LLT<M> chol(g);
        if(chol.info()!=Success) return 2;
        M beta=chol.solve(c);
        M U(d,p), q(d,h);
        M H = M::Zero(d,d);
        M D=M::Zero(2*k+1,2*k+1);
        M obs=M::Zero(2*k+1,h);
        D(0,0)=N-p;
        obs.row(0)=yy.transpose()-(c.array()*beta.array()).colwise().sum().matrix();
        // Store coefficients grouped by factor, then term, then level.
        auto off=[&](int a){return a<k ? a*r : r*k+(a-k)*s;};
        auto len=[&](int a){return a<k ? r : s;};
        M tmp(n,p);
        for(int a=0;a<k;a++) {
            int zi=z[a];
            tmp.array()=w.array().colwise()*(ns.array()*A.col(zi).array());
            U.middleRows(a*r,r)=product(B,tmp);
            auto part=U.middleRows(r*k+a*s,s);
            part.setZero();
            for (int i=0;i<n;i++)
                part.row(sid[i])+=nr[i]*A(i,zi)*w.row(i);
            // Design and response products for a normalized sum of copies.
            for(int i=0;i<r;i++) {
                U.row(a*r+i)*=root[i];
                q.row(a*r+i)=ry.row(i*nz+zi)/root[i];
            }
            for(int j=0;j<s;j++) {
                part.row(j)*=root[r+j];
                q.row(r*k+a*s+j)=sy.row(j*nz+zi)/root[r+j];
            }
            obs.row(1+a)=rnorm.row(zi)-q.middleRows(a*r,r).array().square().colwise().sum().matrix();
        }
        M proj=chol.solve(U.transpose());
        M neg=-U;
        H=product(neg,proj);
        q.noalias()-=U*beta;
        // Add unprojected random-design products. Extra repeated levels
        // have no fixed component and no cross-factor component.
        for(int a=0;a<k;a++) for(int b=0;b<=a;b++) {
            // Global basis indices of linear slopes are stored in the last
            // row of the design-index lookup following the models.
            const int pos=Z[models*nz+z[b]];
            int j=0; while(j<p && f[j]!=pos) ++j;
            if (j==p) return 3;
            for (int factor=0;factor<2;factor++) {
                int ia=a+factor*k,ib=b+factor*k, aa=off(ia),bb=off(ib), count=len(ia);
                double trace=0;
                for(int u=0;u<count;u++) {
                    int t=u+(factor==1?r:0);
                    double val=U(aa+u,j)/root[t];
                    H(aa+u,bb+u)+=val;
                    if(a!=b) H(bb+u,aa+u)+=val;
                    trace+=(mult[t]-1)*val*val;
                    if (a==b) D(0,1+ia)+=(mult[t]-1)*val;
                }
                D(1+ia,1+ib)=D(1+ib,1+ia)=trace;
            }
            M cross=M::Zero(r,s);
            for(int i=0;i<n;i++) cross.col(sid[i])+=A(i,z[a])*A(i,z[b])*B.col(i);
            cross.array().colwise()*=root.head(r).array();
            cross.array().rowwise()*=root.tail(s).transpose().array();
            H.block(off(a),off(k+b),r,s)+=cross;
            H.block(off(k+b),off(a),s,r)+=cross.transpose();
            if (a!=b) {
                H.block(off(b),off(k+a),r,s)+=cross;
                H.block(off(k+a),off(b),s,r)+=cross.transpose();
            }
        }
        for(int a=0;a<2*k;a++) {
            int i=off(a), ni=len(a);
            D(0,a+1)+=H.block(i,i,ni,ni).trace();
            D(a+1,0)=D(0,a+1);
            obs.row(1+a)+=q.middleRows(i,ni).array().square().colwise().sum().matrix();
            for(int b=0;b<=a;b++) {
                D(1+a,1+b)+=H.block(i,off(b),ni,len(b)).squaredNorm();
                D(1+b,1+a)=D(1+a,1+b);
            }
        }
        // Unbiased quadratic moment equations, then truncate negative
        // variance components at the boundary before the mixed solve.
        M components=D.ldlt().solve(obs);
        if(!components.allFinite() || components.row(0).minCoeff()<=0) return 4;
        for(int y=0;y<h;y++) {
            double *sol=out+(model*h+y)*nx;
            double *vs=vout+(model*h+y)*7;
            V scale(d);
            vs[0]=components(0,y);
            for(int a=0;a<2*k;a++) {
                vs[1+a]=std::max(0.,components(1+a,y));
                scale.segment(off(a),len(a)).setConstant(std::sqrt(vs[1+a]/vs[0]));
            }
            // Solve (I + L Z'M_X Z L) u = L Z'M_X y by diagonally
            // preconditioned conjugate gradients. Z L u is estimation only.
            V rhs=scale.cwiseProduct(q.col(y)), err=rhs;
            V diag=(1+scale.array().square()*H.diagonal().array()).inverse();
            V dir=diag.cwiseProduct(err), u=V::Zero(d);
            double rho=err.dot(dir),tol=1e-18*rhs.squaredNorm();
            V arg(d),step(d);
            int it=0;
            for (; err.squaredNorm()>tol && it<2*d+10; it++) {
                arg=scale.cwiseProduct(dir);
                cblas_dgemv(CblasColMajor,CblasNoTrans,d,d,1,H.data(),d,arg.data(),1,0,step.data(),1);
                step.array()=step.array()*scale.array()+dir.array();
                double alpha=rho/dir.dot(step);
                u+=alpha*dir; err-=alpha*step;
                arg=diag.cwiseProduct(err);
                double next=err.dot(arg);
                dir=arg+dir*(next/rho); rho=next;
            }
            if(!u.allFinite() || err.squaredNorm()>tol) return 5;
            V fixed=beta.col(y)-proj*scale.cwiseProduct(u);
            for(int j=0;j<p;j++) sol[f[j]]=fixed(j);
        }
    }
    return 0;
}
