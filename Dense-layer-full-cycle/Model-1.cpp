#include<iostream>
#include<stdexcept>
#include<optional>// This makes that it can return something or nothing at all
#include<vector>
#include<cmath>

using namespace std;

class Tensor2D
{
private:
    int ro , co;
    vector<float> data;
    Tensor2D(vector<float> d , int r , int c): data(move(d)) , ro(r) , co(c){}
public:
    //static makes it that the class itself can used before 
    static optional<Tensor2D> create(vector<float> d, int r , int c){ // create is just a func name
        if ((r*c) != d.size())
        {
            return nullopt; // Object never constructed just empty
        }
        return Tensor2D(d , r , c);
    }
    
    int row() const{
        return ro;
    }

    int col() const{
        return co;
    }

    vector<float> value() const{
        return data;
    }
};

class Dense_Layer{
private:
    const Tensor2D& x, y;
    int hs;
    vector<float> w1 , w2 , b1 , b2;

    
    
    
public:
    Dense_Layer(const Tensor2D& i , const Tensor2D& o , int hid  ):
        x(i),
        y(o), 
        hs(hid), 
        w1((i.col()*hs), 0.00f),
        b1(hs, 0.00f),
        b2(o.col(), 0.00f),
        w2((hs*o.col()), 0.00f)
    {}

    vector<float> tempx = x.value(), z1 , z2 , a1 , a2;
        
    
    vector<float> RelU(vector<float>& x1) const{
        vector<float> temp;
        temp.reserve(x1.size());
        for(const float& i : x1){
            if( i < 0.00f){
                temp.emplace_back(0.00f);
            }
            else{
                temp.emplace_back(i);
            }
        }
        return temp;
    } 


    vector<float> RelU_grad(vector<float>& x1) const{
        vector<float> temp;
        temp.reserve(x1.size());
        for(const float& i : x1){
            if( i < 0.00f){
                temp.emplace_back(0.00f);
            }
            else{
                temp.emplace_back(1.00f);
            }
        }
        return temp;
    }
    

    vector<float> dot(const vector<float>& vec,const vector<float>& w , int in_size, int com , int out_size) const {
        int i , j , k;
        vector<float> temp;
        temp.reserve(in_size*out_size);
        
        // Works by column finishes the column first and next row not like the textbook style matrix multiplication precess we learned but the concept is same.
        for(j = 0 ; j < in_size ; j++){
            for(i = 0 ; i < out_size ; i++){
                float sum = 0 ;
                for(k = 0 ; k < com ; k++){
                    sum += vec[k + j*com]*w[i + k*out_size];
                }
                temp.emplace_back(sum);
            }
        }

        return temp;
    }

    void vadd(vector<float>& a , vector<float>& b ,int size){
        int c = 0;
        if(!(a.empty())){
            for(float& t : a){
                t = t + b[c];
                c++;
                if(c % size == 0){
                    c = 0;
                }
            }
        }
        else{
            throw invalid_argument("Sorry Nothing to add to");
        }
    }

    vector<float> sub(const vector<float>& a ,const vector<float>& b) const{
        vector<float> temp ;
        temp.reserve(a.size());
        float diff;
        if(a.empty() || b.empty()){
            throw invalid_argument("Argument Empty");
        }
        else{
            for(int i  = 0; i < a.size() ; i++){
                diff  = a[i] - b[i];
                temp.emplace_back(diff);
            }
        }
        return temp;
    }


    vector<float> softmax(vector<float>& x1 , int row , int col) {
        vector<float> temp;
        temp.reserve(row*col);
        float mx = 1e-17f , sume = 0; // setting the max very low to tackle the max value being negative
        int i , j ;
        for( i = 0 ; i < row ; i++){
            sume = 0;
            mx = x1[i*col];
            for ( j = 0 ; j < col ; j++){
                if(mx < x1[j + i*col]){
                    mx =  x1[j + i*col];
                }
            }
            for(j = 0 ; j < col ; j++){
                sume += exp(x1[j + i*col] - mx);
            }
            for( j = 0 ; j < col ; j++){
                temp.emplace_back(exp(x1[j + i*col] - mx) / sume);
            }
        }

        return temp;
    }


    vector<float> forward(){
        vector<float> x1 = dot(tempx , w1 , x.row(), x.col() , hs);
        vadd( x1, b1 , hs); // matching b1s size (hs)
        z1 = x1;
        a1  = RelU(x1);
        vector<float> x2 = dot(a1 , w2 , x.row() ,hs , y.col());
        vadd(x2 , b2, y.col());// matching b2s size (y.col)
        z2 = x2;
        a2  =  softmax(z2 , x.row() , y.col());
        return a2;
    }

    vector<float> Trans2D(const vector<float>& d ,const int row ,const int col) const{
        int r ,cal , c;
        vector<float> trans;
        trans.reserve(row*col);
        for ( r = 0 ; r<col ; r++){
            for(c =0 ;c < row ; c++){
                cal = r + (col*c);
                trans.emplace_back(d[cal]);
            }
        }
        return trans;
        
    }

    vector<float> neumul(const vector<float>& a , const vector<float>& b) const{
        vector<float> temp;
        temp.reserve(a.size());
        for (int i = 0 ; i < a.size() ; i++){
            temp.emplace_back(a[i]*b[i]);
        }
        return temp;
    }

    vector<float> collapse_sum(const vector<float>& a , int row , int col) const{
        vector<float> temp;
        temp.reserve(col);
        for(int i = 0 ; i< col ; i++){
            float sum = 0;
            for(int j = 0 ; j < row ; j++){
                sum += a[i + j*col];
            }   
            temp.emplace_back(sum);
        }
        return temp;
    }

    vector<float> scale(const vector<float>& a , float m) const{
        vector<float> temp ;
        temp.reserve(a.size());
        for (const float& t : a){
            temp.emplace_back(t*m);
        }
        return temp;
    }

    void fullc(float lr) {
        vector<float> error_slope ,hidden_error ,  hidden_slope ;
        error_slope = sub( forward() , y.value());

        hidden_error = dot(error_slope , Trans2D(w2, hs, y.col()), x.row() , y.col() , hs);
        hidden_slope = neumul(hidden_error , RelU_grad(z1));

        w2 = sub(w2 , scale(dot(Trans2D(a1 , x.row() , hs) ,error_slope, hs ,x.row() , y.col() ), lr));
        b2 = sub(b2,scale(collapse_sum(error_slope , x.row() , y.col()), lr));

        w1 = sub(w1 , scale(dot(Trans2D(tempx , x.row() , x.col()) , hidden_slope , x.col() , x.row() , hs ) , lr ));
        b1 = sub(b1 , scale(collapse_sum(hidden_slope , x.row() , hs), lr));
    }

    vector<float> show(){
        return tempx;
    }
};

int main(){

    return 0;
}